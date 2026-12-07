"""Time the scripted sGNN box model alone (no OpenMM): energy + forces, CUDA, float64.

Usage: python torch_profile.py MODEL_DIR NAME.pt [NAME.pt ...]
For each model: mean wall ms per forward+backward (synchronised), kernel launches per call,
and energy/force agreement with the first model. Also prints the top CUDA kernels for the first model.
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch

model_dir = Path(sys.argv[1])
ref = np.load(model_dir/'dmff_reference.npz')
pos0 = torch.tensor(ref['positions_nm'], dtype=torch.float32, device='cuda')  # OpenMM-Torch passes float32 for mixed
box = torch.tensor(ref['box_nm'], dtype=torch.float32, device='cuda')
ref_e = float(ref['energies'].sum())
ref_f = torch.tensor(ref['forces'].reshape(-1, 3), device='cuda')


def call(m):
    pos = pos0.clone().requires_grad_(True)
    e = m(pos, box)
    e.backward()
    return e.detach(), pos.grad


baseline = None
for i, name in enumerate(sys.argv[2:]):
    m = torch.jit.load(str(model_dir/name), map_location='cuda')
    for _ in range(5):  # TorchScript profiling executor needs a few warm-up calls
        e, g = call(m)
    torch.cuda.synchronize()
    n = 20
    t = time.perf_counter()
    for _ in range(n):
        e, g = call(m)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t)/n*1e3
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
        call(m)
        torch.cuda.synchronize()
    events = prof.key_averages()
    launches = sum(ev.count for ev in events if ev.key in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC'))
    gpu_us = sum(ev.self_device_time_total for ev in events if ev.device_type == torch.autograd.DeviceType.CUDA)
    if baseline is None:
        baseline = (e, g)
        d = ''
    else:
        d = f'  dE={float(e-baseline[0]):+.2e} kJ/mol  max|dF|={float((g-baseline[1]).abs().max()):.2e}'
    df = -g.double() - ref_f
    d += f'  vs DMFF: dE={float(e)-ref_e:+.4f} kJ/mol  F RMS={float(df.pow(2).mean().sqrt()):.4f} max={float(df.abs().max()):.3f} kJ/mol/nm'
    print(f'{name:22s} {ms:8.2f} ms/call  launches={launches:6d}  GPU busy={gpu_us/1e3:7.2f} ms  '
          f'peak mem={torch.cuda.max_memory_allocated()/2**20:7.0f} MiB{d}', flush=True)
    if i == 0:
        print(events.table(sort_by='self_device_time_total', row_limit=12), flush=True)
    del m
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
