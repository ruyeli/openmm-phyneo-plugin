// Opt-in mixed adapter. Build against the archived dispersion sources and
// retain their NOTICE.txt and LICENSE.DMFF when redistributing the adapter.
#include "Device.h"
#include "MixedCudaEngine.cu"
#include <algorithm>
#include <array>
#include <cstring>

namespace NativeDispersion {
namespace Mixed {
// OpenMM stores mixed positions in reordered, periodically imaged arrays.
// Reconstruct the same coordinates as ContextImpl::getPositions(), including
// the cell offset. Casting the wrapped coordinates directly to float can
// otherwise change the real-space cutoff decision.
__global__ void readPositions(int n, const float4* pos, const float4* corr, const int* order,
                              const int4* offsets, double3 box, double* precise, float* x, int* invalid) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n)
        return;
    int id = order[i];
    float4 a = pos[i], b = corr[i];
    int4 offset = offsets[i];
    double r[3] = {double(a.x)+b.x-offset.x*box.x,
                   double(a.y)+b.y-offset.y*box.y,
                   double(a.z)+b.z-offset.z*box.z};
    for (int k = 0; k < 3; ++k) {
        double v = r[k];
        if (!isfinite(float(v))) {
            atomicExch(invalid, 1);
            v = 0;
        }
        precise[3*id+k] = v;
        x[3*id+k] = float(v);
    }
}

__global__ void setInfluence(size_t count, int nx, int ny, int nz, float3 box,
                             float alpha, int c, float* influence) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < count) {
        int z = nz/2+1;
        influence[i] = green(i/(ny*z), (i/z)%ny, i%z, nx, ny, nz, box.x, box.y, box.z, alpha, c);
    }
}

template<bool Energy>
__global__ void applyInfluence(size_t count, int nz, const float* influence,
                               cufftComplex* mesh, double* output) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    double e = 0;
    if (i < count) {
        float g = influence[i];
        cufftComplex v = mesh[i];
        if (Energy) {
            int d = i%(nz/2+1);
            double re = v.x, im = v.y;
            e = -double(g)*(re*re+im*im);
            if (d != 0 && !(nz%2 == 0 && d == nz/2))
                e *= 2;
        }
        mesh[i] = make_cuFloatComplex(g*v.x, g*v.y);
    }
    if (Energy) {
        __shared__ double sum[256];
        sum[threadIdx.x] = e;
        __syncthreads();
        for (int s = 128; s; s /= 2) {
            if (threadIdx.x < s)
                sum[threadIdx.x] += sum[threadIdx.x+s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            output[blockIdx.x] = sum[0];
    }
}

__global__ void writeForces(int n, const int* order, const double* forces, const double* realEnergy,
                            int stride, unsigned long long* out, int* invalid) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n)
        return;
    int id = order[i];
    // The upstream real-space kernel signals overlapping atoms with NaN.
    if (!isfinite(realEnergy[id]))
        atomicExch(invalid, 1);
    if (out) {
        for (int k = 0; k < 3; ++k) {
            double f = forces[3*id+k];
            if (!isfinite(f) || fabs(f) > 1.e9)
                atomicExch(invalid, 1);
            else
                atomicAdd(out+i+k*stride, (unsigned long long)((long long)(f*4294967296.0)));
        }
    }
}

class Device final : public DeviceEngine, private CudaEngine {
    const size_t blocks;
    float* influence = nullptr;
    double* values = nullptr;
    int4* offsets = nullptr;
    int* invalid = nullptr;
    std::array<double, 3> previous = {};
    std::vector<int4> savedOffsets;
    std::vector<double> hostEnergy;
    void cleanup() {
        cudaFree(influence);
        cudaFree(values);
        cudaFree(offsets);
        cudaFree(invalid);
    }
public:
    explicit Device(const Parameters& params) : CudaEngine(params), blocks((spectrumCount+255)/256),
            hostEnergy(p.n+3*blocks) {
        try {
            check(cudaMalloc(&influence, 3*spectrumCount*sizeof(float)));
            check(cudaMalloc(&values, hostEnergy.size()*sizeof(double)));
            check(cudaMalloc(&offsets, p.n*sizeof(int4)));
            check(cudaMalloc(&invalid, sizeof(int)));
        } catch (...) {
            cleanup();
            throw;
        }
    }
    ~Device() override { cleanup(); }
    double evaluateMixed(const double* box, CUstream stream, const void* cells,
                         CUdeviceptr positions, CUdeviceptr corrections, CUdeviceptr order,
                         int stride, CUdeviceptr force, bool energy) override {
        // The existing neighbor list, spread/gather and cuFFT plans all use
        // the default stream. Complete any producer on a different stream.
        if (stream)
            check(cudaStreamSynchronize(stream));
        if (savedOffsets.empty() || std::memcmp(savedOffsets.data(), cells, p.n*sizeof(int4))) {
            check(cudaMemcpy(offsets, cells, p.n*sizeof(int4), cudaMemcpyHostToDevice));
            savedOffsets.resize(p.n);
            std::memcpy(savedOffsets.data(), cells, p.n*sizeof(int4));
        }
        const int* ids = reinterpret_cast<const int*>(order);
        const int atomBlocks = (p.n+127)/128;
        check(cudaMemset(invalid, 0, sizeof(int)));
        readPositions<<<atomBlocks, 128>>>(p.n, reinterpret_cast<const float4*>(positions),
            reinterpret_cast<const float4*>(corrections), ids, offsets, make_double3(box[0],box[1],box[2]),
            preciseX, x, invalid);
        list->update(preciseX, box);
        realKernel<<<(p.n+3)/4, 128>>>(p.n, x, q, list->getOffsets(), list->getNeighbors(),
            box[0], box[1], box[2], p.cutoff, p.alpha, forces, values);
        bool refresh = !std::equal(box, box+3, previous.begin());
        int nx = p.grid[0], ny = p.grid[1], nz = p.grid[2];
        for (int c = 0; c < 3; ++c) {
            float* g = influence+c*spectrumCount;
            if (refresh)
                setInfluence<<<blocks, 256>>>(spectrumCount, nx, ny, nz,
                    make_float3(box[0], box[1], box[2]), p.alpha, c, g);
            check(cudaMemset(realMesh, 0, count*sizeof(float)));
            spreadGather<<<atomBlocks, 128>>>(p.n, nx, ny, nz, x, q, box[0], box[1], box[2],
                                              c, realMesh, forces, false);
            fftcheck(cufftExecR2C(forward, realMesh, spectrum));
            if (energy)
                applyInfluence<true><<<blocks, 256>>>(spectrumCount, nz, g, spectrum, values+p.n+c*blocks);
            else
                applyInfluence<false><<<blocks, 256>>>(spectrumCount, nz, g, spectrum, nullptr);
            if (force) {
                fftcheck(cufftExecC2R(inverse, spectrum, realMesh));
                spreadGather<<<atomBlocks, 128>>>(p.n, nx, ny, nz, x, q, box[0], box[1], box[2],
                                                  c, realMesh, forces, true);
            }
        }
        writeForces<<<atomBlocks, 128>>>(p.n, ids, forces, values, stride,
            reinterpret_cast<unsigned long long*>(force), invalid);
        check(cudaGetLastError());
        int error;
        check(cudaMemcpy(&error, invalid, sizeof(int), cudaMemcpyDeviceToHost));
        std::copy(box, box+3, previous.begin());
        if (error)
            throw std::runtime_error("Invalid native dispersion geometry or force");
        if (!energy)
            return 0;
        check(cudaMemcpy(hostEnergy.data(), values, hostEnergy.size()*sizeof(double), cudaMemcpyDeviceToHost));
        double total = 0;
        for (double v : hostEnergy)
            total += v;
        if (!std::isfinite(total))
            throw std::runtime_error("Invalid native dispersion energy");
        return total;
    }
};
}
DeviceEngine* createDevice(const Parameters& p) { return new Mixed::Device(p); }
}
