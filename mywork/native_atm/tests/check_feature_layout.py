"""Compare the actual assembled MLP inputs, independently of the final energy and gradient."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sgnn_features import directed_edges, feature_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    directory = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
    info = json.loads((directory/'export.json').read_text())
    n = info['molecules']
    with np.load(directory/'sgnn_graph.npz', allow_pickle=True) as data:
        graph = dict(data)
    graph['atoms_per_molecule'] = info['atoms_per_molecule']
    rows, inverse = feature_layout(graph, True)
    edges = directed_edges(graph, 1)
    report = dict(rows_per_molecule=len(inverse), distinct_rows=len(rows['feat_atypes']),
                  vector_uses=sum(len(a) for k,a in edges.items() if k not in ('head', 'tail')),
                  directed_vectors=len(edges['head']), frames={})
    original, reuse, fast = [torch.jit.load(str(directory/f'sgnn_{k}.pt'), map_location='cpu').block
                             for k in ('box', 'reuse_edges', 'map_edges_split')]
    restore = torch.from_numpy(inverse)
    width = graph['feat_atypes'].shape[-1]
    if not torch.equal(original.fc0_w0[:, width:], fast.fc0_w0):
        raise ValueError('Dynamic weights differ')
    ref = np.load(directory/'dmff_reference.npz')
    box = torch.tensor(ref['box_nm'], dtype=torch.float32).double()*10
    for name in ('pdb', '0', '200', '1000', '2000', 'wrapped'):
        if name == 'pdb':
            xyz = ref['positions_nm']
        elif name == 'wrapped':
            xyz = np.load(directory/'frame_0.npy')
            xyz[::2] += ref['box_nm'][0]
        else:
            xyz = np.load(directory/f'frame_{name}.npy')
        pos = torch.tensor(xyz, dtype=torch.float32).double()*10
        expected = original.features(pos, box).float().reshape(n, len(inverse), -1)
        full = reuse.features(pos, box).index_select(1, restore)
        dynamic = fast.features(pos, box).index_select(1, restore)
        if not (torch.equal(full, expected) and torch.equal(dynamic, expected[:, :, width:])):
            raise ValueError(f'Feature mismatch at {name}')
        # Compare the split projection plus cached bias with the trained affine layer.
        first = expected @ original.fc0_w0.T + original.fc0_b0
        reduced = fast.features(pos, box) @ fast.fc0_w0.T + fast.fc0_b0
        delta = (first - reduced.index_select(1, restore)).abs().max().item()
        if not delta < .0001:
            raise ValueError(f'First layer mismatch at {name} of {delta}')
        report['frames'][name] = dict(exact_channels=full.numel(), exact_dynamic=dynamic.numel(),
                                      max_affine_delta=delta)
        print(name, report['frames'][name], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
