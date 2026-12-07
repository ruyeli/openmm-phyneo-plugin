"""Can the sGNN forward+backward be captured in a CUDA graph? Which op breaks capture?

Usage: python graph_capture_test.py MODEL_DIR NAME.pt
Captures energy + autograd forces like OpenMM-Torch does, on a side stream after warm-up.
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch

model_dir = Path(sys.argv[1])
ref = np.load(model_dir/'dmff_reference.npz')
m = torch.jit.load(str(model_dir/sys.argv[2]), map_location='cuda')
pos = torch.tensor(ref['positions_nm'], dtype=torch.float32, device='cuda').requires_grad_(True)
box = torch.tensor(ref['box_nm'], dtype=torch.float32, device='cuda')


def step():
    e = m(pos, box)
    (g,) = torch.autograd.grad(e, pos)
    return e, g


s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(5):
        e_ref, g_ref = step()
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(graph):
        e_out, g_out = step()
except Exception as exc:
    print('CAPTURE FAILED:', str(exc).splitlines()[0])
    sys.exit(1)
graph.replay()
torch.cuda.synchronize()
print('capture OK; replay dE', float(e_out - e_ref), 'max|dF|', float((g_out - g_ref).abs().max()))
n = 50
t = time.perf_counter()
for _ in range(n):
    graph.replay()
torch.cuda.synchronize()
print(f'graph replay {(time.perf_counter()-t)/n*1e3:.2f} ms/call')
t = time.perf_counter()
for _ in range(n):
    step()
torch.cuda.synchronize()
print(f'eager (scripted) {(time.perf_counter()-t)/n*1e3:.2f} ms/call')
