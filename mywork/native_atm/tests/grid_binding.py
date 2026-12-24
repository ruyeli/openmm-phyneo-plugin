"""Smoke-test the native mesh preview and CPU and Reference box updates."""
from pathlib import Path
import os
import unittest

import numpy as np
import openmm as mm
from openmm import unit

from bench import make_system, context
from dispersion_grid import grid_for_box, add_adaptive_dispersion, mesh_status
from dispersion_450 import add_correction, E

ORIGINAL = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'


class GridBindingTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for box in ([1.4,5,5], [np.nan,5,5], [0,10,10], np.eye(3)+.1, [5,6], [100,100,100]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                grid_for_box(box)
        for cutoff, tol in ((0, 1e-4), (.7, .5), (.7, 0.), (.7, np.nan)):
            with self.subTest(cutoff=cutoff, tolerance=tol), self.assertRaises(ValueError):
                grid_for_box([3., 3., 3.], cutoff, tol)

    def test_cpu_box(self):
        coords = np.array([[.02,.18,.06], [.25,.43,.27], [.31,.32,.65]])
        q = np.array([[.001,.0002,.0001], [.002,.0003,.0002], [.001,.0002,.0001]])
        for platform in ('Reference', 'CPU'):
            with self.subTest(platform=platform):
                system = make_system(3, 2.)
                system.addForce(mm.CMMotionRemover())
                params = add_adaptive_dispersion(system, q, np.eye(3)*2.)
                with self.assertRaises(ValueError):
                    add_adaptive_dispersion(system, q, np.eye(3)*2.)
                # Mimic the archived runner, which removes an earlier force.
                system.removeForce(0)
                ctx = context(system, platform)
                ctx.setPositions(coords)
                with self.assertRaises(ValueError):
                    mesh_status(ctx, params['force_index'])
                previous = params['grid']
                replans = 0
                for z in (2., 2.01, 2.5, 2.):
                    box = np.diag([2., 2., z])
                    grid = grid_for_box(box.diagonal())
                    replans += int(grid != previous)
                    previous = grid
                    ctx.setPeriodicBoxVectors(*box)
                    new = ctx.getState(getEnergy=True, getForces=True)
                    self.assertEqual(mesh_status(ctx), dict(grid=grid, replans=replans))
                    ref = make_system(3, 2.)
                    ref.setDefaultPeriodicBoxVectors(*box)
                    add_correction(ref, q, box, cutoff=.7, grid=grid, library_path=ORIGINAL)
                    fixed = context(ref, platform)
                    fixed.setPositions(coords)
                    expected = fixed.getState(getEnergy=True, getForces=True)
                    self.assertAlmostEqual(new.getPotentialEnergy().value_in_unit(E),
                                           expected.getPotentialEnergy().value_in_unit(E), places=10)
                    np.testing.assert_allclose(new.getForces(asNumpy=True).value_in_unit(E/unit.nanometer),
                        expected.getForces(asNumpy=True).value_in_unit(E/unit.nanometer), rtol=0, atol=1.e-10)
                    del fixed
                self.assertEqual(replans, 2)
                del ctx


if __name__ == '__main__':
    unittest.main()
