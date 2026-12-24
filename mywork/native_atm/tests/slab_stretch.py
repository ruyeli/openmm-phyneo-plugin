"""Replay the 4815 ps C4–H5 scan in the monomer model for each checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from sgnn_ts_mixed import SGNNForceGraphSafe, SGNNForceMixed


def scan(folder, geometry, radii):
    meta = json.loads((folder/'export.json').read_text())
    graph = folder/'sgnn_graph.npz'
    d = geometry[5]-geometry[4]
    axis = d/np.linalg.norm(d)
    row = dict(checkpoint_sha256=meta['checkpoint_sha256'], graph_sha256=hashlib.sha256(graph.read_bytes()).hexdigest())
    for precision, cls in [('mixed', SGNNForceMixed), ('double', SGNNForceGraphSafe)]:
        model = torch.jit.script(cls(str(graph), pos_scale=10.).eval())
        e0 = float(model(torch.tensor(geometry)))
        values, force = [], []
        for r in radii:
            moved = geometry.copy()
            moved[5] = moved[4]+axis*r
            x = torch.tensor(moved, requires_grad=True)
            e = model(x)
            grad, = torch.autograd.grad(e, x)
            values.append(float(e.detach())-e0)
            force.append(float(-axis @ grad[5].numpy()))
        row[precision] = dict(relative_kj_mol=values, outward_force_kj_mol_nm=force)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    alpha = Path(os.environ['SLAB']).parent/'alpha'
    path = alpha/'diag_450K_blowup/f4815.npy'
    old = alpha/'models/ep09999_hex450K_pdb'
    current = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
    x = np.load(path).reshape(-1, 20, 3)[528].astype(float)
    L = np.load(current/'dmff_reference.npz')['box_nm'].diagonal()
    x -= np.round((x-x[0])/L)*L
    radii = np.arange(60, 271, 2)/1000
    report = dict(frame=str(path.resolve()), frame_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  molecule=528, carbon=4, hydrogen=5, starting_nm=float(np.linalg.norm(x[5]-x[4])),
                  radius_nm=radii.tolist())
    for epoch, folder in [('5987', current), ('9999', old)]:
        report[epoch] = row = scan(folder, x, radii)
        values = np.array(row['mixed']['relative_kj_mol'])
        print(epoch, 'radius and dE', list(zip(radii[::5].tolist(), np.round(values[::5], 3).tolist())))
        print('largest mixed vs double difference', np.max(abs(values-row['double']['relative_kj_mol'])))
    control = json.loads((path.parent/'sgnn_scan.json').read_text())['C4-H5 nm / dE']
    discrepancy = max(abs(report['9999']['mixed']['relative_kj_mol'][report['radius_nm'].index(r)]-e)
                      for r, e in control)
    report['max_archived_control_difference'] = discrepancy
    print('largest archived control difference', discrepancy)
    if discrepancy > .1:
        raise ValueError('Scan does not reproduce the archived control')
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
