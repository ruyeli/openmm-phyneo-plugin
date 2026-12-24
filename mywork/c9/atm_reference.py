"""Reference all-atom ATM (triple-dipole) energy and forces. numpy + numba; units nm, kJ/mol.
E = scale * sum_{i<j<k} C9_ijk (1+3 cos1 cos2 cos3)/(r12 r13 r23)^3 * S(r12)S(r13)S(r23), each r < rc.
Periodic triangles are built from one image choice around atom i, so they always close (rc <= L/2)."""
import csv
from pathlib import Path
import numpy as np
from numba import njit, prange
HERE = Path(__file__).resolve().parent
TYPES = [6, 7, 8, 9]                       # CH2 C, CH2 H, CH3 C, CH3 H (ep1500 XML types)

def load_c9(name='c9_table.csv', col='C9_kj_mol_nm9'):
    t = np.zeros((4, 4, 4)); ix = {v: n for n, v in enumerate(TYPES)}
    from itertools import permutations
    for r in csv.DictReader(open(HERE/name)):
        for p in permutations([ix[int(r[k])] for k in ('type1', 'type2', 'type3')]): t[p] = float(r[col])
    return t

@njit(parallel=True, fastmath=False)
def atm(x, typ, mol, loc, allow, box, c9, rc, rs, edges):
    """allow[a,b]: may atoms a,b of ONE molecule form a pair of a triple? Returns E3mol, E2mol, E1mol, forces,
    histogram of E3mol by longest side (bins 'edges'), number of triples."""
    n = len(x); nb = len(edges)-1
    E = np.zeros((n, 3)); H = np.zeros((n, nb)); cnt = np.zeros(n); F = np.zeros((n, n if n < 200 else 1, 3))
    rc2 = rc*rc
    for i in prange(n):
        J = np.empty(n, np.int64); D = np.empty((n, 3)); R = np.empty(n); m = 0
        for j in range(i+1, n):
            if mol[i] == mol[j] and not allow[loc[i], loc[j]]: continue
            d0 = x[j, 0]-x[i, 0]; d1 = x[j, 1]-x[i, 1]; d2 = x[j, 2]-x[i, 2]
            if box > 0: d0 -= box*np.round(d0/box); d1 -= box*np.round(d1/box); d2 -= box*np.round(d2/box)
            r2 = d0*d0+d1*d1+d2*d2
            if r2 < rc2: J[m] = j; D[m, 0] = d0; D[m, 1] = d1; D[m, 2] = d2; R[m] = r2; m += 1
        for a in range(m):
            for b in range(a+1, m):
                j, k = J[a], J[b]
                if mol[j] == mol[k] and not allow[loc[j], loc[k]]: continue
                e0 = D[b, 0]-D[a, 0]; e1 = D[b, 1]-D[a, 1]; e2 = D[b, 2]-D[a, 2]
                X = R[a]; Y = R[b]; Z = e0*e0+e1*e1+e2*e2
                if Z >= rc2: continue
                u = X+Y-Z; v = X+Z-Y; w = Y+Z-X; P = u*v*w; q = X*Y*Z; q15 = q**-1.5; q25 = q15/q
                C = c9[typ[i], typ[j], typ[k]]; g = C*(q15+.375*P*q25)
                s = np.ones(3); ds = np.zeros(3); rr = (X, Y, Z)
                for t in range(3):
                    r = np.sqrt(rr[t])
                    if r > rs:
                        z = (r-rs)/(rc-rs); s[t] = 1-z**3*(10-15*z+6*z*z); ds[t] = -30*z*z*(1-z)**2/(rc-rs)/(2*r)
                S = s[0]*s[1]*s[2]; e = g*S
                nm = 0 if (mol[i] != mol[j] and mol[i] != mol[k] and mol[j] != mol[k]) else (2 if mol[i] == mol[j] == mol[k] else 1)
                E[i, nm] += e; cnt[i] += 1
                if nm == 0:
                    rm = np.sqrt(max(X, Y, Z)); h = np.searchsorted(edges, rm)-1
                    if 0 <= h < nb: H[i, h] += e
                if n < 200:
                    dx = C*(-1.5*q15/X+.375*((v*w)*1+(u*w)*1-(u*v)*1)*q25-.375*2.5*P*q25/X)*S+g*ds[0]*s[1]*s[2]
                    dy = C*(-1.5*q15/Y+.375*((v*w)*1-(u*w)*1+(u*v)*1)*q25-.375*2.5*P*q25/Y)*S+g*ds[1]*s[0]*s[2]
                    dz = C*(-1.5*q15/Z+.375*(-(v*w)*1+(u*w)*1+(u*v)*1)*q25-.375*2.5*P*q25/Z)*S+g*ds[2]*s[0]*s[1]
                    ee = (e0, e1, e2)
                    for c in range(3):
                        fij = 2*dx*D[a, c]; fik = 2*dy*D[b, c]; fjk = 2*dz*ee[c]     # force on first atom of each pair
                        F[i, i, c] += fij+fik; F[i, j, c] += fjk-fij; F[i, k, c] += -fik-fjk
    f = np.zeros((n, 3))
    if n < 200:
        for i in range(n): f += F[i]
    return E.sum(0), f, H.sum(0), cnt.sum()

def allow_matrix(rule):
    """'different_molecules' or 'beyond_5_bonds' (atom order C H H H | C H H x4 | C H H H)."""
    M = np.zeros((20, 20), np.bool_)
    if rule == 'different_molecules': return M
    C = [0, 4, 7, 10, 13, 16]; par = np.zeros(20, int)
    for n, c in enumerate(C): par[c:c+(4 if n == 0 else 3)] = n
    par[16:20] = 5
    for a in range(20):
        for b in range(20): M[a, b] = abs(par[a]-par[b])+(a not in C)+(b not in C) > 5
    return M
