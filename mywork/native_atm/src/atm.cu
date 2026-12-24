// Embedded after Geometry.h by CMake and compiled by OpenMM.
// Always reconstruct positions and select all three edges in FP64. Scalar
// switches the radial factors, angular term and derivatives independently.
using namespace atm;
struct Edge {
    double x, y, z;
    Radial radial;
    int atom, mol;
};
static_assert(sizeof(Edge) == ATM_EDGE_BYTES, "ATM edge allocation mismatch");

__device__ inline double3 xyz(const real4* pos, const float4* correction, int i) {
    real4 a = pos[i];
    double3 r = make_double3(a.x, a.y, a.z);
    if (correction) {
        float4 b = correction[i];
        r.x += b.x;
        r.y += b.y;
        r.z += b.z;
    }
    return r;
}

extern "C" __global__ void buildEdges(const real4* pos, const float4* correction,
        const int* order, const int* mol, int n, double lx, double ly, double lz,
        double rc2, double start, double invWidth, int capacity,
        Edge* edges, int* sizes, int* status, const int* rowSizes,
        const int* rows, int width, const int* inverse) {
    int lane = threadIdx.x % 32;
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    for (int i = warp; i < n; i += gridDim.x*blockDim.x/32) {
        double3 a = xyz(pos, correction, i);
        int mi = mol[order[i]];
        int size = 0;
        int end = width ? rowSizes[order[i]] : n;
        for (int base = width ? 0 : i+1; base < end; base += 32) {
            int j = base+lane;
            if (width)
                j = j < end ? inverse[rows[(long long)order[i]*width+j]] : n;
            bool keep = false;
            int mj = 0;
            double3 d;
            double r2 = 0;
            if (j > i && j < n) {
                mj = mol[order[j]];
                if (mi != mj) {
                    d = xyz(pos, correction, j);
                    d.x -= a.x;
                    d.y -= a.y;
                    d.z -= a.z;
                    if (lx > 0) {
#ifdef ATM_FUSED
                        // Match the fused filter exactly during overflow replay.
                        d.x -= lx*nearbyint(d.x*(1./lx));
                        d.y -= ly*nearbyint(d.y*(1./ly));
                        d.z -= lz*nearbyint(d.z*(1./lz));
#else
                        d.x -= lx*nearbyint(d.x/lx);
                        d.y -= ly*nearbyint(d.y/ly);
                        d.z -= lz*nearbyint(d.z/lz);
#endif
                    }
                    r2 = d.x*d.x+d.y*d.y+d.z*d.z;
                    if (!(r2 > 0 && isfinite(r2)))
                        atomicExch(status+1, 1);
                    keep = r2 < rc2;
                }
            }
            unsigned int mask = __ballot_sync(0xffffffff, keep);
            int index = size+__popc(mask & ((1u << lane)-1));
            if (keep && index < capacity) {
                edges[(long long)i*capacity+index] = {d.x, d.y, d.z, radial(r2, start, invWidth), j, mj};
            }
            size += __popc(mask);
        }
        if (!lane) {
            // A fused block has already handled every row that fit. Only
            // overflow rows are evaluated by the global-memory fallback.
#ifdef ATM_FUSED
            sizes[i] = size > ATM_ROW_CAPACITY ? size : 0;
#else
            sizes[i] = size;
#endif
            atomicMax(status, size);
        }
    }
}

template<class T>
__device__ inline T warpSum(T x) {
    for (int step = 16; step; step /= 2)
        x += __shfl_down_sync(0xffffffff, x, step);
    return x;
}

__device__ inline unsigned long long fixedForce(double x) {
    return (unsigned long long)__double2ll_rn(x*4294967296.);
}

__device__ inline void contribute(unsigned long long* f, int stride, int atom,
                                  unsigned long long x, unsigned long long y, unsigned long long z) {
    atomicAdd(f+atom, x);
    atomicAdd(f+atom+stride, y);
    atomicAdd(f+atom+2*stride, z);
}

// i is the smallest device index. A warp visits the slots following j in
// its row. This counts each triangle once even for unsorted neighbor IDs.
extern "C" __global__ void evaluateATM(const Edge* edges, const int* sizes, int capacity,
        int maxSize, int n, const int* order, const int* types, const double* c9,
        double scale, double rc2, double start, double invWidth, int stride,
        unsigned long long* force, double* energy, unsigned long long* count) {
    int lane = threadIdx.x % 32;
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int warps = gridDim.x*blockDim.x/32;
    double e = 0;
    unsigned long long num = 0;
    for (long long id = warp; id < (long long)n*maxSize; id += warps) {
        int i = id % n;
        int a = id / n;
        int m = sizes[i];
        if (a+1 >= m)
            continue;
        const Edge* list = edges+(long long)i*capacity;
        Edge j = list[a];
        int offset = 16*types[order[i]]+4*types[order[j.atom]];
        unsigned long long kx=0, ky=0, kz=0;
        double jx=0, jy=0, jz=0;
        for (int b = a+lane+1; b < m; b += 32) {
            Edge k = list[b];
            if (k.mol == j.mol)
                continue;
            double dx = k.x-j.x, dy = k.y-j.y, dz = k.z-j.z;
            // jk must connect the SAME images of j and k used for ij and ik.
            double r2 = dx*dx+dy*dy+dz*dz;
            if (r2 >= rc2)
                continue;
            auto z = radial(r2, start, invWidth);
            Scalar coeff = Scalar(scale*c9[offset+types[order[k.atom]]]);
            auto t = force ? triangle<true>(j.radial, k.radial, z, coeff)
                           : triangle<false>(j.radial, k.radial, z, coeff);
            e += t.energy;
            ++num;
            if (force) {
                jx += Scalar(dx)*t.fz-Scalar(j.x)*t.fx;
                jy += Scalar(dy)*t.fz-Scalar(j.y)*t.fx;
                jz += Scalar(dz)*t.fz-Scalar(j.z)*t.fx;
                auto fx = fixedForce(-Scalar(k.x)*t.fy-Scalar(dx)*t.fz);
                auto fy = fixedForce(-Scalar(k.y)*t.fy-Scalar(dy)*t.fz);
                auto fz = fixedForce(-Scalar(k.z)*t.fy-Scalar(dz)*t.fz);
                kx += fx; ky += fy; kz += fz;
                contribute(force, stride, k.atom, fx, fy, fz);
            }
        }
        if (force) {
            kx = warpSum(kx); ky = warpSum(ky); kz = warpSum(kz);
            jx = warpSum(jx); jy = warpSum(jy); jz = warpSum(jz);
            if (!lane) {
                // Apply the exact opposite sum in OpenMM fixed-point units,
                // so quantization cannot impart net momentum to the system.
                auto fx = fixedForce(jx), fy = fixedForce(jy), fz = fixedForce(jz);
                contribute(force, stride, i, -kx-fx, -ky-fy, -kz-fz);
                contribute(force, stride, j.atom, fx, fy, fz);
            }
        }
    }
    num = warpSum(num);
    e = warpSum(e);
    if (!lane) {
        atomicAdd(count, num);
        if (energy)
            energy[warp] += e;
    }
}
