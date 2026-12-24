"""PhyNEO triple-dipole dispersion. Internal units are nm and kJ/mol."""
import csv
import ctypes as ct
import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
C9_FILE = ROOT.parent / 'c9' / 'c9_table.csv'
SCALE_NAME = 'phyneo_atm_scale'
GROUP = 28
SEARCHES = ('scan', 'cell', 'shared', 'split', 'tiles')


def read_c9(path=C9_FILE):
    """Symmetric table. The four zero-based indices correspond to XML types 6..9."""
    table = np.full((4, 4, 4), np.nan)
    with open(path, newline='') as stream:
        for row in csv.DictReader(stream):
            indices = tuple(int(row['type'+str(i)]) - 6 for i in (1, 2, 3))
            if min(indices) < 0 or max(indices) > 3 or not np.isnan(table[indices]):
                raise ValueError(f'Invalid or duplicated C9 entry {indices}')
            for key in itertools.permutations(indices):
                table[key] = float(row['C9_kj_mol_nm9'])
    if not np.all(np.isfinite(table) & (table > 0)):
        raise ValueError('Expected all 20 positive, finite C9 entries')
    return table


def hexane_sites(topology, xml_path):
    """Read types from ep1500 residue templates and molecules from bond connectivity."""
    from xml.etree import ElementTree
    templates = ElementTree.parse(xml_path).find('Residues')
    types = {(r.get('name'), a.get('name')): int(a.get('type')) - 6
             for r in templates.findall('Residue') for a in r.findall('Atom')}
    sites = np.array([types[a.residue.name, a.name] for a in topology.atoms()], dtype=np.int32)
    adjacency = [[] for _ in sites]
    for a, b in topology.bonds():
        adjacency[a.index].append(b.index)
        adjacency[b.index].append(a.index)
    molecules = np.full(len(sites), -1, dtype=np.int32)
    mol = 0
    for i in range(len(sites)):
        if molecules[i] != -1:
            continue
        todo = [i]
        members = []
        molecules[i] = mol
        while todo:
            j = todo.pop()
            members.append(j)
            for k in adjacency[j]:
                if molecules[k] == -1:
                    molecules[k] = mol
                    todo.append(k)
        if sorted(sites[members]) != [0]*4 + [1]*8 + [2]*2 + [3]*6:
            raise ValueError('Expected a connected hexane with ep1500 types 6..9')
        mol += 1
    return sites, molecules


_libraries = {}


def _library(library):
    name = str(Path(library or ROOT / 'build' / 'libPhyNEOATM.so').resolve())
    if name not in _libraries:
        lib = ct.CDLL(name)
        ints = np.ctypeslib.ndpointer(np.int32, ndim=1, flags='C_CONTIGUOUS')
        doubles = np.ctypeslib.ndpointer(np.float64, ndim=3, shape=(4, 4, 4), flags='C_CONTIGUOUS')
        lib.atm_add_force.argtypes = [ct.c_void_p, ct.c_int, ints, ints, doubles,
                                      ct.c_double, ct.c_double, ct.c_double, ct.c_int, ct.c_int]
        lib.atm_add_force.restype = ct.c_int
        if hasattr(lib, 'atm_add_force_v2'):
            lib.atm_add_force_v2.argtypes = [*lib.atm_add_force.argtypes, ct.c_int]
            lib.atm_add_force_v2.restype = ct.c_int
        if hasattr(lib, 'atm_add_force_v3'):
            lib.atm_add_force_v3.argtypes = [*lib.atm_add_force_v2.argtypes, ct.c_int, ct.c_double,
                                             ct.c_double, ct.c_int]
            lib.atm_add_force_v3.restype = ct.c_int
            lib.atm_search_stats.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_longlong)]
            lib.atm_search_stats.restype = ct.c_int
        if hasattr(lib, 'atm_add_force_v4'):
            lib.atm_add_force_v4.argtypes = [*lib.atm_add_force_v3.argtypes, ct.c_int]
            lib.atm_add_force_v4.restype = ct.c_int
        lib.atm_last_count.argtypes = [ct.c_void_p, ct.c_int]
        lib.atm_last_count.restype = ct.c_longlong
        lib.atm_last_error.restype = ct.c_char_p
        _libraries[name] = lib
    return _libraries[name]


def add_atm(system, types, molecules, *, rc=.9, rs=.8, scale=1.09, periodic=True,
            group=GROUP, table=C9_FILE, library=None, arithmetic='double',
            search='scan', skin=.2, pair_cutoff=.7, pair_group=30, kernel='warp'):
    """Attach one native force. Types are 0..3 (XML types minus 6). Return force index.

    For sharp-cutoff checks set rs=rc. For unswitched isolated clusters use
    periodic=False, rc=None, rs=None. Distances are in nm, energies in kJ/mol.
    The original 'warp' kernel uses double geometry with optional mixed math.
    With mixed arithmetic and a buffered list, 'rows' uses cached FP32 vectors,
    FP64 cutoff checks near the boundary and compensated local force sums.
    'fused' constructs those rows directly in shared memory on the GPU.
    OpenMM Context precision is independent. CPU always uses FP64.
    'cell' uses an independent CUDA Verlet list. 'shared', 'split' and 'tiles'
    are for use with the optional shared-list dispersion adapter.
    """
    if arithmetic not in ('double', 'mixed'):
        raise ValueError("ATM arithmetic must be 'double' or 'mixed'")
    n = system.getNumParticles()
    for data, maximum in ((types, 3), (molecules, np.iinfo(np.int32).max)):
        values = np.asarray(data)
        if (values.shape != (n,) or values.dtype.kind not in 'iu' or
                np.any(values < 0) or np.any(values > maximum)):
            raise ValueError('Expected one valid integer type and molecule ID per particle')
    if rc is None:
        if periodic or rs is not None:
            raise ValueError('No cutoff requires periodic=False, rs=None')
        rc = rs = np.inf
    elif not (np.isfinite(rc) and rs is not None and 0 <= rs <= rc and rc > 0):
        raise ValueError('Expected 0 <= rs <= rc, rc > 0')
    for force in system.getForces():
        if force.getForceGroup() == group or force.getName() == 'PhyNEO Axilrod-Teller-Muto':
            raise ValueError('ATM already present or force group occupied')
    lib = _library(library)
    args = (int(system.this), n, np.ascontiguousarray(types, dtype=np.int32),
            np.ascontiguousarray(molecules, dtype=np.int32), read_c9(table),
            scale, rc, rs, int(periodic), group)
    if search not in SEARCHES:
        raise ValueError(f'Expected one of {SEARCHES}')
    if kernel not in ('warp', 'rows', 'fused'):
        raise ValueError("Expected kernel='warp', 'rows' or 'fused'")
    if kernel in ('rows', 'fused'):
        if arithmetic != 'mixed' or not periodic or search == 'scan':
            raise ValueError('Row kernel needs mixed arithmetic and a buffered periodic search')
        if not hasattr(lib, 'atm_add_force_v4'):
            raise ValueError('Rebuild libPhyNEOATM.so for the row kernel')
        idx = lib.atm_add_force_v4(*args, 1, SEARCHES.index(search), skin, pair_cutoff, pair_group,
                                   2 if kernel == 'fused' else 1)
    elif search != 'scan':
        if not hasattr(lib, 'atm_add_force_v3'):
            raise ValueError('Rebuild libPhyNEOATM.so for neighbor lists')
        idx = lib.atm_add_force_v3(*args, arithmetic == 'mixed', SEARCHES.index(search),
                                   skin, pair_cutoff, pair_group)
    elif arithmetic == 'mixed':
        if not hasattr(lib, 'atm_add_force_v2'):
            raise RuntimeError('Rebuild libPhyNEOATM.so for mixed arithmetic')
        idx = lib.atm_add_force_v2(*args, 1)
    else:
        idx = lib.atm_add_force(*args)
    if idx < 0:
        raise ValueError(lib.atm_last_error().decode())
    return idx


def add_pair_margin(system, *, margin=.001, group=29):
    """Opt in to extra OpenMM candidate padding for the ep1500 slab.

    The new force contributes zero. Its extra search distance is in nm.
    Physical cutoffs and the dispersion and ATM Verlet skins are unchanged.
    """
    import openmm as mm
    from openmm import unit
    pairs = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)]
    if len(pairs) != 1 or pairs[0].getNonbondedMethod() != mm.CustomNonbondedForce.CutoffPeriodic:
        raise ValueError('Expected one periodic ep1500 short-range force')
    if not (np.isfinite(margin) and margin > 0 and 0 <= group <= 31):
        raise ValueError('Invalid OpenMM search margin or group')
    if any(f.getForceGroup() == group for f in system.getForces()):
        raise ValueError('Pair margin force group occupied')
    pair = pairs[0]
    guard = mm.CustomNonbondedForce('0')
    guard.setName('PhyNEO pair search margin (zero energy)')
    guard.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    guard.setCutoffDistance(pair.getCutoffDistance().value_in_unit(unit.nanometer)+margin)
    guard.setForceGroup(group)
    for _ in range(system.getNumParticles()):
        guard.addParticle([])
    for k in range(pair.getNumExclusions()):
        guard.addExclusion(*pair.getExclusionParticles(k))
    return system.addForce(guard)


def last_count(context, force_index, *, library=None):
    """Number of eligible triples in the most recent evaluation of this force."""
    lib = _library(library)
    count = lib.atm_last_count(int(context.this), force_index)
    if count < 0:
        raise RuntimeError(lib.atm_last_error().decode())
    return count


def search_stats(context, force_index, *, library=None):
    """CUDA list diagnostics for the supplied Context. Counts are directed."""
    lib = _library(library)
    keys = ('builds', 'atm_calls', 'pair_calls', 'atm_candidates', 'pair_candidates',
            'capacity_growths', 'tile_retries')
    out = (ct.c_longlong*len(keys))()
    if lib.atm_search_stats(int(context.this), force_index, out) < 0:
        raise ValueError(lib.atm_last_error().decode())
    return dict(zip(keys, out))
