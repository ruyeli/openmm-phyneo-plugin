"""Construct the device dispersion force with a mesh chosen from the live box."""
import ctypes as ct
from pathlib import Path

import numpy as np

DEFAULT_LIBRARY = Path(__file__).resolve().parent/'build/libDeviceDispersion.so'
_libraries = {}


def _library(path):
    name = str(Path(path or DEFAULT_LIBRARY).resolve())
    if name not in _libraries:
        lib = ct.CDLL(name)
        doubles = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        integers = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        lib.nd_add_adaptive_force.argtypes = [ct.c_void_p, ct.c_int, doubles, doubles, ct.c_double,
                                              ct.c_double, ct.c_int, integers, ct.POINTER(ct.c_double)]
        lib.nd_add_adaptive_force.restype = ct.c_int
        lib.nd_grid_for_box.argtypes = [doubles, ct.c_double, ct.c_double, integers, ct.POINTER(ct.c_double)]
        lib.nd_grid_for_box.restype = ct.c_int
        lib.nd_mesh_status.argtypes = [ct.c_void_p, ct.c_int, integers]
        lib.nd_mesh_status.restype = ct.c_int
        lib.nd_last_error.restype = ct.c_char_p
        _libraries[name] = lib
    return _libraries[name]


def _lengths(box, cutoff):
    box = np.asarray(box, dtype=np.float64)
    if box.shape == (3,):
        box = np.diag(box)
    if (box.shape != (3, 3) or not np.isfinite(box).all() or np.any(box.diagonal() <= 2*cutoff)
            or np.sum(abs(box - np.diag(box.diagonal()))) > 1e-12):
        raise ValueError('Expected orthorhombic lengths greater than twice the cutoff')
    return np.ascontiguousarray(box.diagonal())


def grid_for_box(box, cutoff=.7, tolerance=1.e-4, *, library_path=None):
    """Preview the native grid for three lengths or diagonal box vectors in nm."""
    lib = _library(library_path)
    grid = np.zeros(3, dtype=np.int32)
    alpha = ct.c_double()
    if lib.nd_grid_for_box(_lengths(box, cutoff), tolerance, cutoff, grid, ct.byref(alpha)) < 0:
        raise ValueError(lib.nd_last_error().decode())
    return grid.tolist()


def add_adaptive_dispersion(system, coefficients, box, cutoff=.7, tolerance=1.e-4, group=30, *, library_path=None):
    """Attach one PME-minus-cutoff force. Use nm and kJ/mol units as in the native binding.

    The grid reported here is for the initial orthorhombic box. Each evaluation
    chooses a grid from the current box in C++. Call mesh_status after evaluation
    for the grid actually used.
    """
    n = system.getNumParticles()
    q = np.ascontiguousarray(coefficients, dtype=np.float64)
    if q.shape != (n, 3):
        raise ValueError('Expected C6, C8, C10 per particle')
    lengths = _lengths(box, cutoff)
    if any(f.getName() == 'NativeDispersionPMEMinusCutoff' for f in system.getForces()):
        raise ValueError('Dispersion correction already present')
    lib = _library(library_path)
    grid = np.zeros(3, dtype=np.int32)
    alpha = ct.c_double()
    index = lib.nd_add_adaptive_force(int(system.this), n, q, lengths,
                                      tolerance, cutoff, group, grid, ct.byref(alpha))
    if index < 0:
        raise ValueError(lib.nd_last_error().decode())
    return dict(force_index=index, group=group, grid=grid.tolist(), alpha_per_nm=alpha.value,
                cutoff_nm=cutoff, tolerance=tolerance, method='adaptive dispersion PME minus cutoff')


def mesh_status(context, index=None, *, library_path=None):
    """Read the last grid and plan replacement count, even after System force renumbering."""
    system = context.getSystem()
    name = 'NativeDispersionPMEMinusCutoff'
    if index is None:
        indices = [i for i, f in enumerate(system.getForces()) if f.getName() == name]
        if len(indices) != 1:
            raise ValueError('Expected one native dispersion correction')
        index = indices[0]
    if not (0 <= index < system.getNumForces() and system.getForce(index).getName() == name):
        raise ValueError('Invalid dispersion force index after system construction')
    lib = _library(library_path)
    out = np.zeros(4, dtype=np.int32)
    if lib.nd_mesh_status(int(context.this), index, out) < 0:
        raise ValueError(lib.nd_last_error().decode())
    return dict(grid=out[:3].tolist(), replans=int(out[3]))
