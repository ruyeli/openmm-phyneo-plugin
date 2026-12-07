"""Step 2 (phyneo_env + torch_runtime): batch the monomer graph into one TorchScript model for the box.

Usage: python script_sgnn.py MODEL_DIR [--per-block K] [--precision double|mixed] [--out NAME]
Reads MODEL_DIR/{sgnn_graph.npz, export.json}; writes MODEL_DIR/sgnn_box.pt (or NAME).
K = molecules per tiled block (must divide the molecule count); default: all molecules in one block
(fewest kernel launches; profile/ shows 73 per block is ~5x slower). mixed = FP64 geometry, FP32 network
(sgnn_ts_mixed.py, as the trainer's mixed mode); default mixed.
Both use SGNNForceGraphSafe (no torch.linalg.inv), so OpenMM-Torch CUDA graphs can capture them.
The module takes OpenMM positions/box in nm and returns kJ/mol (the DMFF offset `mu` once per molecule).
Uses Codex's unmodified sgnn_ts.py (developer port from plugin commit 4ef5e9c).
Adapted from Codex's train_1204/hex_slab_350K_sgnn/script_model.py.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import Tensor

SGNN_TS = Path(__file__).resolve().parent/'vendor'  # unmodified sgnn_ts.py, see vendor/NOTICE.md
sys.path.insert(0, str(SGNN_TS))
from sgnn_ts import SGNNForce  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgnn_ts_mixed import SGNNForceGraphSafe, SGNNForceMixed  # noqa: E402


class BoxForce(torch.nn.Module):
    """Sum of identical blocks of `per_block` molecules; one block = one tiled graph."""

    def __init__(self, block, atoms_per_block: int, n_atoms: int):
        super().__init__()
        self.block = block
        self.atoms_per_block = atoms_per_block
        self.n_atoms = n_atoms

    def forward(self, positions: Tensor, box: Tensor) -> Tensor:
        assert positions.size(0) == self.n_atoms
        total = positions.new_zeros(()).double()
        for start in range(0, self.n_atoms, self.atoms_per_block):
            total = total + self.block(positions[start:start+self.atoms_per_block], box)
        return total


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--per-block', type=int)
    parser.add_argument('--out', default='sgnn_box.pt')
    parser.add_argument('--precision', choices=['double', 'mixed'], default='mixed')
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    info = json.loads((model_dir/'export.json').read_text())
    n, apm = info['molecules'], info['atoms_per_molecule']
    count = args.per_block or n  # one block
    if n % count:
        raise ValueError(f'--per-block {count} does not divide {n} molecules')
    with np.load(model_dir/'sgnn_graph.npz', allow_pickle=True) as data:
        tile = dict(data)
    for key in ('bonds', 'angles', 'diheds'):
        tile[key] = np.concatenate([tile[key] + i*apm for i in range(count)])
    for key, source in [('fi_bonds', 'bonds'), ('fi_angles0', 'angles'), ('fi_angles1', 'angles'), ('fi_diheds', 'diheds')]:
        indices = tile[key]
        stride = len(tile[source]) // count
        tile[key] = np.concatenate([np.where(indices < 0, -1, indices+i*stride) for i in range(count)])
    for key in ('b0', 'cos_a0', 'feat_atypes', 'weights', 'nb_connect'):
        tile[key] = np.concatenate([tile[key]]*count)
    tile['mu'] *= count  # DMFF offset applied once per molecule
    path = Path(os.environ['TMPDIR'])/'tile.npz'
    np.savez(path, **tile)
    cls = SGNNForceMixed if args.precision == 'mixed' else SGNNForceGraphSafe
    model = BoxForce(cls(str(path), pos_scale=10.0), apm*count, apm*n).eval()
    torch.jit.script(model).save(str(model_dir/args.out))
    if args.out == 'sgnn_box.pt':
        info['torchscript_molecules_per_block'] = count
        info['torchscript_precision'] = args.precision
        (model_dir/'export.json').write_text(json.dumps(info, indent=2)+'\n')
    print(f'wrote {model_dir/args.out}: {n} molecules in blocks of {count}, {args.precision}')


if __name__ == '__main__':
    main()
