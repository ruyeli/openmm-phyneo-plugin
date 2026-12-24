"""Measure a separate MD window with the optional CUDA 13 CUPTI helper."""
import ctypes
import os
from pathlib import Path
import subprocess
import time


def gpu_load():
    cmd = ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits']
    rows = subprocess.check_output(cmd, text=True).strip().splitlines()
    return dict(processes=len(rows), own_visible=any(s.split(',')[0].strip()==str(os.getpid()) for s in rows))


def force_groups(ctx, active, unit, np):
    from phyneo_atm import GROUP
    masks = {'short_range': {2}, 'multipoles': {5}, 'dispersion': {30}, 'sgnn': {31}}
    if active:
        masks['atm'] = {GROUP}
    masks['all'] = -1
    ctx.getState(getEnergy=True, groups={31})  # refresh OpenMM-Torch after restoring coordinates
    result = {}
    for label, mask in masks.items():
        st = ctx.getState(getEnergy=True, getForces=True, groups=mask)
        e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        times = []
        for block in range(6):
            start = time.perf_counter()
            for _ in range(10):
                ctx.getState(getForces=True, groups=mask)
            if block:
                times.append((time.perf_counter()-start)*100)
        result[label] = dict(energy=e, ms=float(np.median(times)), batches_ms=times)
    if abs(sum(r['energy'] for k,r in result.items() if k!='all')-result['all']['energy']) > .1:
        raise ValueError('Warm group energy sum mismatch')
    return result


def trace(ctx, integrator, steps, torch):
    directory = Path(os.environ['TMPDIR'])
    probe = ctypes.CDLL(str(directory/'profile.so'))
    file = directory/'kernels.tsv'
    probe.stopTrace.argtypes = [ctypes.c_char_p]
    torch.cuda.synchronize()
    err = probe.startTrace()
    if err:
        raise RuntimeError(f'CUPTI startup error {err}')
    integrator.step(steps)
    ctx.getState(getPositions=True)
    torch.cuda.synchronize()
    err = probe.stopTrace(os.fsencode(file))
    if err:
        raise RuntimeError(f'CUPTI output error {err}')
    calls = []
    for line in file.read_text().splitlines()[1:]:
        count, ns, registers, shared, kernel = line.split('\t', 4)
        calls.append(dict(kernel=kernel[:140], count=int(count), ms_per_step=int(ns)*1.e-6/steps,
                          registers=int(registers), shared_bytes=int(shared)))
    calls.sort(key=lambda r: -r['ms_per_step'])
    names = ('checkMotion', 'binAtoms', 'listFromCells', 'buildEdges', 'evaluateATM', 'evaluateRows', 'evaluateFused')
    native = [r for r in calls if r['kernel'] in names]
    # Totals over all matching kernel names, including calls beyond the top 18.
    # Kernel names alone cannot attribute individual calls to a specific layer.
    selected = {}
    for fragment in ('CatArrayBatchedCopy', 'd884gemm'):
        matches = [r for r in calls if fragment in r['kernel']]
        selected[fragment] = dict(count=sum(r['count'] for r in matches),
                                  ms_per_step=sum(r['ms_per_step'] for r in matches))
    return dict(steps=steps, total_kernel_ms_per_step=sum(r['ms_per_step'] for r in calls),
                atm_kernel_ms_per_step=sum(r['ms_per_step'] for r in native), atm=native,
                selected=selected, top=calls[:18])
