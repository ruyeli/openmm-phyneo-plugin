"""Opt-in mixed sGNN exports for homogeneous boxes using the archived runner on PYTHONPATH."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from script_sgnn import BoxForce, SGNNForceMixed
from sgnn_ts_mixed import inv3


SOURCES = {'fi_bonds': 'bonds', 'fi_angles0': 'angles', 'fi_angles1': 'angles', 'fi_diheds': 'diheds'}
VARIANTS = ('cast', 'split', 'reuse', 'reuse_split', 'map', 'map_split',
            'reuse_edges', 'map_edges', 'map_edges_split')


def feature_layout(graph, reuse):
    """Select rows using topology alone. No sharing of values between molecules."""
    rows = {key: graph[key].reshape(-1, graph[key].shape[-1]) for key in ('feat_atypes', *SOURCES)}
    if not reuse:
        return rows, np.empty(0, dtype=np.int64)
    # Reuse only rows with identical atom types and ordered source indices
    # (including padding). Verify each field separately.
    key = np.concatenate(list(rows.values()), axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    compact = {k: v[first] for k, v in rows.items()}
    for k, v in rows.items():
        if not np.array_equal(compact[k][inverse], v):
            raise ValueError(f'Failed to reconstruct {k}')
    return compact, inverse


def tile_graph(graph, count, rows):
    """Tile the original geometry and subgraphs, but only the selected input rows."""
    tile = dict(graph)
    offsets = np.arange(count)[:, None, None] * graph['atoms_per_molecule']
    for source in ('bonds', 'angles', 'diheds'):
        tile[source] = (graph[source] + offsets).reshape(-1, graph[source].shape[-1])
    for key, source in SOURCES.items():
        indices = rows[key]
        offsets = np.arange(count)[:, None, None] * len(graph[source])
        tile[key] = np.where(indices < 0, -1, indices + offsets)
    tile['feat_atypes'] = np.broadcast_to(rows['feat_atypes'], (count, *rows['feat_atypes'].shape))
    for key in ('b0', 'cos_a0', 'weights', 'nb_connect'):
        tile[key] = np.concatenate([graph[key]] * count)
    tile['mu'] = graph['mu'] * count
    stream = BytesIO()
    np.savez(stream, **tile)
    stream.seek(0)
    return stream


class Messages(torch.nn.Module):
    """Restore the original slot order before using the runner's message rule."""

    message_pass = SGNNForceMixed.message_pass

    def __init__(self, block, inverse):
        super().__init__()
        self.max_valence = block.max_valence
        self.w = block.w
        self.register_buffer('nb_connect', block.nb_connect)
        self.register_buffer('restore', torch.from_numpy(inverse))

    def forward(self, fin: Tensor) -> Tensor:
        if self.restore.numel() > 0:
            fin = fin.index_select(1, self.restore)
        return self.message_pass(fin.reshape(-1, 2 * self.max_valence - 1, fin.size(-1)))


class MappedMessages(torch.nn.Module):
    """Apply the linear message rule directly to the distinct rows of each molecule."""

    def __init__(self, block, inverse):
        super().__init__()
        # Apply the original message operation to a basis at export time. Each
        # column records how a distinct input row enters the subgraphs.
        n = block.feat_atypes.size(1)
        messages = Messages(block, inverse)
        per_molecule = len(inverse) // (2 * block.max_valence - 1)
        messages.nb_connect = messages.nb_connect[:per_molecule]
        basis = torch.eye(n, dtype=messages.nb_connect.dtype).unsqueeze(0)
        self.register_buffer('mapping', messages(basis))

    def forward(self, fin: Tensor) -> Tensor:
        return torch.matmul(self.mapping, fin).reshape(-1, fin.size(-1))


class FeatureForce(SGNNForceMixed):
    """Keep the runner's FP64 geometry, trained layers, message rule and energy reduction."""

    def __init__(self, tile, inverse, variant):
        super().__init__(tile, pos_scale=10.0)
        cls = MappedMessages if variant.startswith('map') else Messages
        self.messages = cls(self, inverse)
        del self.nb_connect
        # Geometry and the backward gather reduction stay in FP64. Only the
        # assembled MLP input needs FP32. Remove unused unpadded index copies.
        for name in SOURCES:
            delattr(self, name)
        if variant.endswith('split'):
            width = self.feat_atypes.size(2)
            static = self.feat_atypes[:1].float() @ self.fc0_w0[:, :width].T
            self.fc0_b0 = static + self.fc0_b0
            self.fc0_w0 = self.fc0_w0[:, width:].contiguous()
            self.feat_atypes = torch.empty((*self.feat_atypes.shape[:2], 0), dtype=torch.float32)
        else:
            self.feat_atypes = self.feat_atypes.float()

    def _gather(self, fic: Tensor, idx_fixed: Tensor, n_pad: int) -> Tensor:
        if n_pad > 0:
            fic = torch.cat([fic, fic.new_zeros(n_pad)])
        return fic.index_select(0, idx_fixed.flatten()).reshape(idx_fixed.shape).float()

    def message_pass(self, fin: Tensor) -> Tensor:
        return self.messages(fin)


def directed_edges(graph, count):
    """Give each directed displacement one slot in a per-molecule table."""
    b, a, d = (graph[k] for k in ('bonds', 'angles', 'diheds'))
    if not len(d):
        raise ValueError('Edge optimization expects a graph with dihedrals')
    uses = [b[:, [1, 0]], a[:, [0, 1]], a[:, [2, 1]],
            d[:, [2, 1]], d[:, [0, 1]], d[:, [3, 2]]]
    # Preserve both directions at periodic half-box ties.
    edges, index = np.unique(np.concatenate(uses), axis=0, return_inverse=True)
    offsets = np.arange(count)[:, None]
    atoms = edges + offsets[:, :, None] * graph['atoms_per_molecule']
    result = dict(head=atoms[:, :, 0].flatten(), tail=atoms[:, :, 1].flatten())
    start = 0
    for name, pairs in zip(('bond', 'angle_i', 'angle_k', 'dih_jk', 'dih_ji', 'dih_kl'), uses):
        local = index.reshape(-1)[start:start + len(pairs)]
        if not np.array_equal(edges[local], pairs):
            raise ValueError(f'Incorrect directed pair for {name}')
        result[name] = (local + offsets * len(edges)).flatten()
        start += len(pairs)
    return result


class EdgeForce(FeatureForce):
    """Use the same FP64 formulas as SGNNForceGraphSafe with shared directed vectors."""

    def __init__(self, tile, inverse, variant, edges):
        super().__init__(tile, inverse, variant)
        for name, array in edges.items():
            self.register_buffer(name, torch.from_numpy(array))
        del self.bonds, self.angles, self.diheds

    def features(self, pos: Tensor, box: Tensor) -> Tensor:
        delta = pos.index_select(0, self.head) - pos.index_select(0, self.tail)
        vectors = self._pbc(delta, box, inv3(box))
        dr = vectors.index_select(0, self.bond)
        fb = (torch.linalg.norm(dr, dim=1) - self.b0) * self.fscale_bond
        ij = vectors.index_select(0, self.angle_i)
        ik = vectors.index_select(0, self.angle_k)
        cos_a = (ij * ik).sum(1) / (torch.linalg.norm(ij, dim=1) * torch.linalg.norm(ik, dim=1))
        fa = (cos_a - self.cos_a0) * self.fscale_angle
        jk = vectors.index_select(0, self.dih_jk)
        ji = vectors.index_select(0, self.dih_ji)
        kl = vectors.index_select(0, self.dih_kl)
        n1 = torch.cross(jk, ji, dim=1)
        n2 = torch.cross(kl, -jk, dim=1)
        fd = (n1 * n2).sum(1) / (torch.linalg.norm(n1, dim=1) * torch.linalg.norm(n2, dim=1))
        return torch.cat([self.feat_atypes,
                          self._gather(fb, self.fi_bonds_fixed, self.fi_bonds_pad),
                          self._gather(fa, self.fi_angles0_fixed, self.fi_angles0_pad),
                          self._gather(fa, self.fi_angles1_fixed, self.fi_angles1_pad),
                          self._gather(fd, self.fi_diheds_fixed, self.fi_diheds_pad)], dim=-1)


def export(directory, variant):
    info = json.loads((directory/'export.json').read_text())
    count = info['molecules']
    with np.load(directory/'sgnn_graph.npz', allow_pickle=True) as data:
        graph = dict(data)
    graph['atoms_per_molecule'] = info['atoms_per_molecule']
    rows, inverse = feature_layout(graph, variant.startswith(('reuse', 'map')))
    tile = tile_graph(graph, count, rows)
    if 'edges' in variant:
        block = EdgeForce(tile, inverse, variant, directed_edges(graph, count))
    else:
        block = FeatureForce(tile, inverse, variant)
    n_atoms = count * info['atoms_per_molecule']
    model = BoxForce(block, n_atoms, n_atoms).eval()
    output = directory/f'sgnn_{variant}.pt'
    torch.jit.script(model).save(str(output))
    print(f'{output.name}  {count} molecules × {len(rows["feat_atypes"])} rows, '
          f'{output.stat().st_size / 2**20:.1f} MiB', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('variants', choices=VARIANTS, nargs='+')
    args = parser.parse_args()
    for variant in args.variants:
        export(args.directory, variant)
