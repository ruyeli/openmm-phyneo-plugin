// One block per center. Share the corrected outgoing edges between threads.
// Each thread gathers the force on one neighbor. A pair of neighbors is
// visited from both ends for forces, once for its energy and count.
#ifdef ATM_ROW_CAPACITY
struct __align__(16) RowVector {
    float x, y, z;
    int molecule;
};

struct LocalSum {
    float sum, error;
    __device__ inline void add(float v) {
        // Explicit round-to-nearest operations preserve the compensation
        // when OpenMM compiles with fast math.
        float y = __fsub_rn(v, error);
        float t = __fadd_rn(sum, y);
        error = __fsub_rn(__fsub_rn(t, sum), y);
        sum = t;
    }
    __device__ inline unsigned long long fixed() const {
        return (unsigned long long)__float2ll_rn(sum*4294967296.f);
    }
};

#ifdef ATM_FUSED
__device__ inline double3 displacement(double4 a, double4 b, double lx, double ly, double lz) {
    double x = b.x-a.x, y = b.y-a.y, z = b.z-a.z;
    return make_double3(x-lx*nearbyint(x*(1./lx)), y-ly*nearbyint(y*(1./ly)), z-lz*nearbyint(z*(1./lz)));
}

extern "C" __global__ __launch_bounds__(128, 6) void evaluateFused(const double4* positions, const int* inverse,
        const int* sizes, const int* neighbors, int width, const int* mol,
        double lx, double ly, double lz, int* status,
#else
extern "C" __global__ void evaluateRows(const Edge* edges, const int* sizes, int capacity, int maxSize,
#endif
        int n, const int* order, const int* types, const double* c9,
        double scale, double rc2, double start, double invWidth, int stride,
        unsigned long long* force, double* energy, unsigned long long* count) {
    __shared__ RowVector vec[ATM_ROW_CAPACITY];
    __shared__ float4 factors[ATM_ROW_CAPACITY];
    __shared__ int kind[ATM_ROW_CAPACITY];
    __shared__ float coefficient[16];
#ifdef ATM_FUSED
    __shared__ int atoms[ATM_ROW_CAPACITY];
    __shared__ int active;
#endif
    double e = 0;
    unsigned long long num = 0;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
#ifdef ATM_FUSED
        // The buffered list uses original IDs. Match buildEdges' ordering
        // predicate in OpenMM's current internal order after any permutation.
        int id = order[i], end = sizes[id];
        double4 center = positions[id];
        if (threadIdx.x == 0)
            active = 0;
        if (threadIdx.x < 16)
            coefficient[threadIdx.x] = float(scale*c9[16*types[id]+threadIdx.x]);
        __syncthreads();
        for (int base = 0; base < end; base += blockDim.x) {
            int k = base+threadIdx.x;
            int j = k < end ? neighbors[(long long)id*width+k] : id;
            int atom = inverse[j];
            bool keep = atom > i && mol[j] != mol[id];
            double3 delta;
            double r2 = 0;
            if (keep) {
                delta = displacement(center, positions[j], lx, ly, lz);
                r2 = delta.x*delta.x+delta.y*delta.y+delta.z*delta.z;
                if (!(r2 > 0 && isfinite(r2)))
                    atomicExch(status+1, 1);
                keep = r2 < rc2;
            }
            int lane = threadIdx.x%32;
            unsigned mask = __ballot_sync(0xffffffff, keep);
            int slot = lane == 0 && mask ? atomicAdd(&active, __popc(mask)) : 0;
            slot = __shfl_sync(0xffffffff, slot, 0)+__popc(mask & ((1u << lane)-1));
            if (keep && slot < ATM_ROW_CAPACITY) {
                Radial r = radial(r2, start, invWidth);
                vec[slot] = {float(delta.x), float(delta.y), float(delta.z), mol[j]};
                factors[slot] = make_float4(r.r2, r.inv, r.h, r.dh);
                kind[slot] = types[j];
                atoms[slot] = atom;
            }
        }
        __syncthreads();
        int m = active;
        if (m < 2 || m > ATM_ROW_CAPACITY) {
            // Do not emit partial forces, energies or counts for dense rows.
            if (threadIdx.x == 0 && m > ATM_ROW_CAPACITY)
                atomicMax(status, m);
            __syncthreads();
            continue;
        }
#else
        int m = sizes[i];
        if (m < 2)
            continue;
        const Edge* list = edges+(long long)i*capacity;
        if (threadIdx.x < 16)
            coefficient[threadIdx.x] = float(scale*c9[16*types[order[i]]+threadIdx.x]);
        for (int a = threadIdx.x; a < m; a += blockDim.x) {
            Edge v = list[a];
            vec[a] = {float(v.x), float(v.y), float(v.z), v.mol};
            factors[a] = make_float4(v.radial.r2, v.radial.inv, v.radial.h, v.radial.dh);
            kind[a] = types[order[v.atom]];
        }
        __syncthreads();
#endif
        for (int a = threadIdx.x; a < m; a += blockDim.x) {
            RowVector j = vec[a];
            float4 v = factors[a];
            Radial first = {v.x, v.y, v.z, v.w};
            int offset = 4*kind[a];
            LocalSum fx = {}, fy = {}, fz = {};
            unsigned int accepted = 0;
            #pragma unroll 2
            for (int b = 0; b < m; ++b) {
                RowVector k = vec[b];
                if (j.molecule == k.molecule || (!force && b <= a))
                    continue;
                float dx = k.x-j.x, dy = k.y-j.y, dz = k.z-j.z;
                float r2 = dx*dx+dy*dy+dz*dz;
                if (needsExactDifference(r2, float(rc2))) {
                    // Keep the same closed triangle and FP64 cutoff as the
                    // warp kernel. Do not independently reimage this edge.
#ifdef ATM_FUSED
                    double3 da = displacement(center, positions[order[atoms[a]]], lx, ly, lz);
                    double3 db = displacement(center, positions[order[atoms[b]]], lx, ly, lz);
                    double x = db.x-da.x, y = db.y-da.y, z = db.z-da.z;
#else
                    double x = list[b].x-list[a].x, y = list[b].y-list[a].y, z = list[b].z-list[a].z;
#endif
                    double exact = x*x+y*y+z*z;
                    if (exact >= rc2)
                        continue;
                    dx = float(x);
                    dy = float(y);
                    dz = float(z);
                    r2 = float(exact);
                } else if (r2 >= float(rc2))
                    continue;
                float4 w = factors[b];
                Radial second = {w.x, w.y, w.z, w.w};
                auto third = radial(r2, start, invWidth);
                float c = coefficient[offset+kind[b]];
                auto term = force ? triangle<true>(first, second, third, c)
                                  : triangle<false>(first, second, third, c);
                if (a < b) {
                    ++accepted;
                    if (energy)
                        e += term.energy;
                }
                if (force) {
                    fx.add(dx*term.fz-j.x*term.fx);
                    fy.add(dy*term.fz-j.y*term.fx);
                    fz.add(dz*term.fz-j.z*term.fx);
                }
            }
            num += accepted;
            if (force) {
                // The two outer forces determine the center force by
                // translation invariance. Balance after quantization.
                auto x = fx.fixed(), y = fy.fixed(), z = fz.fixed();
#ifdef ATM_FUSED
                contribute(force, stride, atoms[a], x, y, z);
#else
                contribute(force, stride, list[a].atom, x, y, z);
#endif
                contribute(force, stride, i, -x, -y, -z);
            }
        }
        __syncthreads();
    }
    num = warpSum(num);
    e = warpSum(e);
    if (threadIdx.x%32 == 0) {
        atomicAdd(count, num);
        if (energy)
            energy[(blockIdx.x*blockDim.x+threadIdx.x)/32] += e;
    }
}
#endif
