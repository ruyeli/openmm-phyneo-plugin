// Directed, original-ID rows survive OpenMM's internal atom permutations.
// Buffers are reused only while every atom remains within half the skin.
__device__ inline double distanceSquared(double4 a, double4 b, double3 box) {
    double x = a.x-b.x, y = a.y-b.y, z = a.z-b.z;
    x -= nearbyint(x/box.x)*box.x;
    y -= nearbyint(y/box.y)*box.y;
    z -= nearbyint(z/box.z)*box.z;
    return x*x+y*y+z*z;
}

extern "C" __global__ void checkMotion(const real4* pos, const float4* correction, const int* order,
        int n, double3 box, double limit2, const double4* ref, double4* x, int* inverse, int* status) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        int id = order[i];
        inverse[id] = i;
        double3 v = xyz(pos, correction, i);
        double4 r = make_double4(v.x, v.y, v.z, 0);
        x[id] = r;
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z))
            atomicExch(status+1, 1);
        if (limit2 > 0 && distanceSquared(r, ref[id], box) >= limit2)
            atomicExch(status, 1);
    }
}

__device__ inline int cellCoordinate(double x, double l, int n) {
    double u = x/l;
    return min(n-1, max(0, int((u-floor(u))*n)));
}
__device__ inline int3 cellIndex(double4 r, double3 box, int3 grid) {
    return make_int3(cellCoordinate(r.x, box.x, grid.x), cellCoordinate(r.y, box.y, grid.y),
                     cellCoordinate(r.z, box.z, grid.z));
}

extern "C" __global__ void binAtoms(const double4* x, int n, double3 box, int3 grid,
        int capacity, int* counts, int* atoms, int* status) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        int3 c = cellIndex(x[i], box, grid);
        int row = (c.x*grid.y+c.y)*grid.z+c.z;
        int slot = atomicAdd(counts+row, 1);
        if (slot < capacity)
            atoms[(long long)row*capacity+slot] = i;
        else
            atomicMax(status, slot+1);
    }
}

// One warp owns each original atom. All 32 lanes see the same output count.
__device__ inline void packNeighbors(int i, int j, bool keep, int lane,
                                     int stride, int* rows, int& count) {
    unsigned mask = __ballot_sync(0xffffffff, keep);
    int slot = count+__popc(mask & ((1u << lane)-1));
    if (keep && slot < stride)
        rows[(long long)i*stride+slot] = j;
    count += __popc(mask);
}

extern "C" __global__ void listFromCells(const double4* x, int n, double3 box, int3 grid,
        int capacity, const int* counts, const int* atoms, double outer2, double inner2,
        int width, int* sizes, int* rows, int shortWidth, int* shortSizes, int* shortRows,
        double4* ref, int* status) {
    int lane = threadIdx.x%32;
    for (int i = (blockIdx.x*blockDim.x+threadIdx.x)/32; i < n; i += gridDim.x*blockDim.x/32) {
        double4 r = x[i];
        int3 c = cellIndex(r, box, grid);
        int total = 0, inner = 0;
        // Visit each periodic cell at most once, even for one or two cells along an axis.
        for (int a = 0; a < min(grid.x, 3); ++a) {
            int u = (c.x+a-1+grid.x)%grid.x;
            for (int b = 0; b < min(grid.y, 3); ++b) {
                int v = (c.y+b-1+grid.y)%grid.y;
                for (int d = 0; d < min(grid.z, 3); ++d) {
                    int w = (c.z+d-1+grid.z)%grid.z;
                    int cell = (u*grid.y+v)*grid.z+w;
                    int m = counts[cell];
                    for (int k = 0; k < m; k += 32) {
                        int j = k+lane < m ? atoms[(long long)cell*capacity+k+lane] : -1;
                        double r2 = j >= 0 && j != i ? distanceSquared(r, x[j], box) : outer2;
                        packNeighbors(i, j, r2 < outer2, lane, width, rows, total);
                        if (shortWidth)
                            packNeighbors(i, j, r2 < inner2, lane, shortWidth, shortRows, inner);
                    }
                }
            }
        }
        if (lane == 0) {
            ref[i] = r;
            sizes[i] = total;
            if (shortWidth) shortSizes[i] = inner;
            atomicMax(status, total);
            atomicMax(status+1, inner);
            atomicAdd((unsigned long long*)(status+2), (unsigned long long)total);
            if (shortWidth) atomicAdd((unsigned long long*)(status+4), (unsigned long long)inner);
        }
    }
}

__device__ inline void append(int i, int j, int stride, int* sizes, int* rows) {
    int slot = atomicAdd(sizes+i, 1);
    if (slot < stride)
        rows[(long long)i*stride+slot] = j;
}

// Regular tiles consist of one consecutive block of 32 device indices and
// 32 possibly nonconsecutive atom IDs. Exclusion tiles contain two blocks.
// Visit them too, deliberately ignoring the pair force's covalent exclusions:
// the dispersion correction needs bonded atoms, and ATM filters by molecule.
extern "C" __global__ void listFromTiles(const double4* x, const int* order, int n, double3 box,
        int regular, const int* tiles, const unsigned int* partners, int special, const int2* exclusions,
        double outer2, double inner2, int width, int* sizes, int* rows,
        int shortWidth, int* shortSizes, int* shortRows) {
    int lane = threadIdx.x%32;
    for (int tile = (blockIdx.x*blockDim.x+threadIdx.x)/32; tile < regular+special;
         tile += gridDim.x*blockDim.x/32) {
        bool exceptional = tile >= regular;
        int2 blocks = exceptional ? exclusions[tile-regular] : make_int2(tiles[tile], -1);
        int ai = blocks.x*32+lane;
        int bj = exceptional ? blocks.y*32+lane : int(partners[tile*32+lane]);
        int i = ai < n ? order[ai] : -1;
        for (int k = 0; k < 32; k++) {
            int aj = __shfl_sync(0xffffffff, bj, k);
            if (i < 0 || aj < 0 || aj >= n || (blocks.x == blocks.y && aj <= ai))
                continue;
            int j = order[aj];
            double r2 = distanceSquared(x[i], x[j], box);
            if (r2 < outer2) {
                append(i, j, width, sizes, rows);
                append(j, i, width, sizes, rows);
                if (r2 < inner2) {
                    append(i, j, shortWidth, shortSizes, shortRows);
                    append(j, i, shortWidth, shortSizes, shortRows);
                }
            }
        }
    }
}

extern "C" __global__ void summarizeRows(const double4* x, double4* ref, int n,
        const int* sizes, const int* shortSizes, int* status) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        ref[i] = x[i];
        atomicMax(status, sizes[i]);
        atomicMax(status+1, shortSizes[i]);
        atomicAdd((unsigned long long*)(status+2), (unsigned long long)sizes[i]);
        atomicAdd((unsigned long long*)(status+4), (unsigned long long)shortSizes[i]);
    }
}
