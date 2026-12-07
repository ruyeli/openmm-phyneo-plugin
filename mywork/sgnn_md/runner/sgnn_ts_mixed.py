"""CUDA-graph-safe and mixed-precision variants of Codex's SGNNForce (train_1204/hex_slab_350K_sgnn/sgnn_ts.py, unmodified).

SGNNForceGraphSafe: identical math, but the box inverse is an explicit 3x3 cross-product formula instead
of torch.linalg.inv, which synchronises with the host and breaks CUDA-graph capture (OpenMM-Torch useCUDAGraphs).
SGNNForceMixed:
Same casting as the trainer's mixed mode (train_1204/train_precision.py, mixed_forward):
geometry features in FP64, then cast to FP32; MLPs and message passing in FP32 with FP32 weights;
subgraph energies cast back to FP64 for the weighted sum, sigma and mu.
"""
import sys
from pathlib import Path
from typing import Optional
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent/'vendor'))  # unmodified sgnn_ts.py, see vendor/NOTICE.md
from sgnn_ts import SGNNForce  # noqa: E402

NN_BUFFERS = ('fc0_w0', 'fc0_w1', 'fc0_w2', 'fc0_b0', 'fc0_b1', 'fc0_b2',
              'fc1_w0', 'fc1_w1', 'fc1_b0', 'fc1_b1', 'fcf_w', 'fcf_b', 'nb_connect')


def inv3(box: Tensor) -> Tensor:
    """Inverse of a 3x3 matrix whose rows are box vectors; capture-safe (no host sync)."""
    r0, r1, r2 = box[0], box[1], box[2]
    c12 = torch.linalg.cross(r1, r2)
    det = torch.dot(r0, c12)
    return torch.stack([c12, torch.linalg.cross(r2, r0), torch.linalg.cross(r0, r1)], dim=1) / det


class SGNNForceGraphSafe(SGNNForce):
    def features(self, pos: Tensor, box: Tensor) -> Tensor:
        dt = pos.dtype
        box_inv = inv3(box)
        dr = self._pbc(pos[self.bonds[:, 1]] - pos[self.bonds[:, 0]], box, box_inv)
        fb = (torch.linalg.norm(dr, dim=1) - self.b0) * self.fscale_bond
        r_ij = self._pbc(pos[self.angles[:, 0]] - pos[self.angles[:, 1]], box, box_inv)
        r_ik = self._pbc(pos[self.angles[:, 2]] - pos[self.angles[:, 1]], box, box_inv)
        cos_a = (r_ij * r_ik).sum(1) / (torch.linalg.norm(r_ij, dim=1) * torch.linalg.norm(r_ik, dim=1))
        fa = (cos_a - self.cos_a0) * self.fscale_angle
        if self.diheds.numel() == 0:
            fd = torch.zeros(1, dtype=dt)
        else:
            di = self.diheds
            ri = pos[di[:, 0]]; rj = pos[di[:, 1]]; rk = pos[di[:, 2]]; rl = pos[di[:, 3]]
            r_jk = self._pbc(rk - rj, box, box_inv); r_ji = self._pbc(ri - rj, box, box_inv)
            r_kl = self._pbc(rl - rk, box, box_inv); r_kj = -r_jk
            n1 = torch.cross(r_jk, r_ji, dim=1); n2 = torch.cross(r_kl, r_kj, dim=1)
            fd = (n1 * n2).sum(1) / (torch.linalg.norm(n1, dim=1) * torch.linalg.norm(n2, dim=1))
        f_bonds = self._gather(fb, self.fi_bonds_fixed, self.fi_bonds_pad)
        f_ang0 = self._gather(fa, self.fi_angles0_fixed, self.fi_angles0_pad)
        f_ang1 = self._gather(fa, self.fi_angles1_fixed, self.fi_angles1_pad)
        f_dih = self._gather(fd, self.fi_diheds_fixed, self.fi_diheds_pad)
        return torch.cat([self.feat_atypes, f_bonds, f_ang0, f_ang1, f_dih], dim=-1)


class SGNNForceMixed(SGNNForceGraphSafe):
    def __init__(self, npz, pos_scale=1.0):
        super().__init__(npz, pos_scale)
        for name in NN_BUFFERS:
            setattr(self, name, getattr(self, name).float())

    def forward(self, positions: Tensor, boxvectors: Optional[Tensor] = None) -> Tensor:
        pos = positions.to(self.box.dtype) * self.pos_scale
        if boxvectors is None:
            box = self.box
        else:
            box = boxvectors.to(self.box.dtype) * self.pos_scale
        feats = self.features(pos, box).float()
        h = torch.tanh(feats @ self.fc0_w0.T + self.fc0_b0)
        h = torch.tanh(h @ self.fc0_w1.T + self.fc0_b1)
        h = torch.tanh(h @ self.fc0_w2.T + self.fc0_b2)
        h = self.message_pass(h)
        h = torch.tanh(h @ self.fc1_w0.T + self.fc1_b0)
        h = torch.tanh(h @ self.fc1_w1.T + self.fc1_b1)
        e_sub = (h @ self.fcf_w.T + self.fcf_b).double()
        return (self.weights @ e_sub[:, 0]) * self.sigma + self.mu
