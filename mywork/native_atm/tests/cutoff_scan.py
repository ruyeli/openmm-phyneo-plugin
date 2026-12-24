"""Static switched energies and molecular pressure increments on the 20 original NPT frames."""
import json
import os
from pathlib import Path

import numpy as np
from openmm import unit
from bench import DATA, context, make_system
from phyneo_atm import GROUP, add_atm, last_count

frames = np.load(Path(os.environ['VAP_B2']).parent/'manybody_ref_package/data/liquid_298K_frames20.npz')
sites = np.load(DATA/'liquid_frame.npz')
np.testing.assert_array_equal(frames['x_nm'][0].reshape(-1, 3), sites['x_nm'])
mass = np.where(sites['type'][:20]%2 == 0, 12.011, 1.008)
scale = 1.09
KJ_PER_MOL_NM3_TO_BAR = 1.e25/6.02214076e23


def scan(rc, rs):
    system = make_system(2000, 3.)
    idx = add_atm(system, sites['type'], sites['molecule'], rc=rc, rs=rs, scale=scale)
    ctx = context(system)
    cpu = context(system, platform='CPU') if rc == 1. else None

    def sample(length, positions):
        ctx.setPeriodicBoxVectors(*np.diag([length]*3))
        ctx.setPositions(positions.reshape(-1, 3))
        state = ctx.getState(getEnergy=True, groups={GROUP})
        return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    rows = []
    for x, length, t in zip(frames['x_nm'], frames['box_nm'], frames['time_ps']):
        center = np.average(x, axis=1, weights=mass)[:, None]
        energy = sample(length, x)
        count = last_count(ctx, idx)
        # Preserve every intramolecular distance. V(lambda) = lambda^3 L^3.
        def pressure(h):
            plus = sample(length*(1+h), x+h*center)
            minus = sample(length*(1-h), x-h*center)
            return -(plus-minus)/(6*h*length**3)*KJ_PER_MOL_NM3_TO_BAR

        p = pressure(1e-5)
        if not rows and abs(p-pressure(5e-6)) > .01:
            raise ValueError('Pressure finite difference did not converge')
        row = dict(time_ps=float(t), energy_per_molecule=energy/100, triples=count, bar=p)
        if cpu is not None:
            # Compare every atom at the proposed cutoff as the cell and
            # configuration change, including after the trial volume moves.
            def evaluate(c):
                c.setPeriodicBoxVectors(*np.diag([length]*3))
                c.setPositions(x.reshape(-1, 3))
                st = c.getState(getEnergy=True, getForces=True, groups={GROUP})
                return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                        st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
                        last_count(c, idx))

            ec, fc, nc = evaluate(cpu)
            eg, fg, ng = evaluate(ctx)
            row.update(cpu_cuda_dE=abs(eg-ec), cpu_cuda_max_dF=float(np.max(np.abs(fg-fc))),
                       cpu_cuda_rms_dF=float(np.sqrt(np.mean((fg-fc)**2))))
            if not (nc == ng == count and abs(eg-energy) < 1.e-8 and
                    row['cpu_cuda_dE'] < 1.e-8 and row['cpu_cuda_max_dF'] < 1.e-6):
                raise ValueError(f'CPU/CUDA mismatch at {t} ps')
        rows.append(row)
    e = np.array([row['energy_per_molecule'] for row in rows])
    p = np.array([row['bar'] for row in rows])
    return dict(rc_nm=rc, rs_nm=rs, scale=scale, energy_per_molecule=float(e.mean()),
                energy_se=float(e.std(ddof=1)/np.sqrt(len(e))), mean_bar=float(p.mean()),
                pressure_se=float(p.std(ddof=1)/np.sqrt(len(p))), frames=rows)


if __name__ == '__main__':
    for rc, rs in ((.8, .7), (.9, .8), (.9, .85), (1., .9), (1.2, 1.1)):
        print(json.dumps(scan(rc, rs), allow_nan=False), flush=True)
