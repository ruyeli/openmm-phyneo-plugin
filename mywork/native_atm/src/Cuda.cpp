#include "Engine.h"
#include "Neighbors.h"
#include "KernelSource.h"
#include <openmm/cuda/CudaContext.h>
#include <openmm/cuda/CudaPlatform.h>
#include <openmm/OpenMMException.h>
#include <algorithm>
#include <climits>

using namespace OpenMM;
namespace atm {
class CudaEngine final : public Engine {
    const Parameters& p;
    CudaContext& cu;
    CudaArray types, molecules, c9, edges, sizes, status, triples;
    CUfunction build, evaluateKernel, rowsKernel;
    std::unique_ptr<Neighbors> neighbors;
    int capacity;
    static constexpr int blockSize = 128;
    static constexpr int rowCapacity = 512;
    // 384 active neighbors fit in about 15 KiB per block. Larger rows
    // are handled separately without a fixed bound on their length.
    static constexpr int fusedCapacity = 384;
public:
    CudaEngine(const Parameters& p, CudaContext& cu) : p(p), cu(cu), capacity(std::min(256, p.n)) {
        cu.setAsCurrent();
        if (!cu.getUseDoublePrecision() && !cu.getUseMixedPrecision())
            throw OpenMMException("ATM: select CUDA double or mixed");
        types.initialize<int>(cu, p.n, "atmTypes");
        types.upload(p.types);
        molecules.initialize<int>(cu, p.n, "atmMolecules");
        molecules.upload(p.molecules);
        c9.initialize<double>(cu, 64, "atmC9");
        c9.upload(p.c9);
        // Three FP64 displacements, four radial values and two integer IDs.
        int edgeBytes = 3*sizeof(double)+4*(p.mixedArithmetic ? sizeof(float) : sizeof(double))+2*sizeof(int);
        edges.initialize(cu, p.rowKernel == 2 ? 1 : size_t(p.n)*capacity, edgeBytes, "atmEdges");
        sizes.initialize<int>(cu, p.n, "atmSizes");
        status.initialize<int>(cu, 2, "atmStatus");
        triples.initialize<long long>(cu, 1, "atmTriples");
        cu.clearBuffer(triples);
        std::map<std::string, std::string> defines = {
            {"ATM_LOCAL_TYPE", p.mixedArithmetic ? "float" : "double"},
            {"ATM_EDGE_BYTES", std::to_string(edgeBytes)}
        };
        if (p.rowKernel)
            defines["ATM_ROW_CAPACITY"] = std::to_string(p.rowKernel == 2 ? fusedCapacity : rowCapacity);
        if (p.rowKernel == 2)
            defines["ATM_FUSED"] = "1";
        CUmodule module = cu.createModule(source, defines);
        if (p.rowKernel)
            rowsKernel = cu.getKernel(module, p.rowKernel == 2 ? "evaluateFused" : "evaluateRows");
        build = cu.getKernel(module, "buildEdges");
        evaluateKernel = cu.getKernel(module, "evaluateATM");
        if (p.search != Search::Scan)
            neighbors.reset(new Neighbors(p, cu, module));
    }
    ~CudaEngine() override { cu.setAsCurrent(); }
    void stats(long long* out) const override {
        if (neighbors) neighbors->stats(out);
    }
    PairList pairs(const Vec3& box) override {
        cu.setAsCurrent();
        return neighbors->update(box, true);
    }
    long long count() const override {
        cu.setAsCurrent();
        long long count;
        triples.download(&count);
        return count;
    }
    double evaluate(ContextImpl&, const Vec3& box, double scale, bool forces, bool energy) override {
        cu.setAsCurrent();
        int n = p.n, stride = cu.getPaddedNumAtoms();
        double lx = box[0], ly = box[1], lz = box[2];
        double rc2 = p.cutoff*p.cutoff, start = p.start, invWidth = p.invWidth;
        CUdeviceptr correction = cu.getUseMixedPrecision() ? cu.getPosqCorrection().getDevicePointer() : 0;
        auto& order = cu.getAtomIndexArray().getDevicePointer();
        int info[2];
        PairList list = neighbors ? neighbors->update(box, false) : PairList{};
        CUdeviceptr inverse = neighbors ? neighbors->getInverse() : 0;
        CUdeviceptr f = forces ? cu.getForce().getDevicePointer() : 0;
        CUdeviceptr e = energy ? cu.getEnergyBuffer().getDevicePointer() : 0;
        cu.clearBuffer(triples);
        if (p.rowKernel == 2) {
            cu.clearBuffer(status);
            CUdeviceptr positions = neighbors->getPositions();
            void* args[] = {&positions, &inverse, &list.counts, &list.atoms, &list.stride,
                            &molecules.getDevicePointer(), &lx, &ly, &lz, &status.getDevicePointer(),
                            &n, &order, &types.getDevicePointer(), &c9.getDevicePointer(), &scale,
                            &rc2, &start, &invWidth, &stride, &f, &e, &triples.getDevicePointer()};
            constexpr int threads = 128;
            int blocks = std::min<long long>(cu.getNumThreadBlocks(), cu.getEnergyBuffer().getSize()/(threads/32));
            cu.executeKernel(rowsKernel, args, std::min(blocks, n)*threads, threads);
            status.download(info);
            if (info[1])
                throw OpenMMException("ATM: overlapping sites or nonfinite geometry");
            if (info[0] <= fusedCapacity)
                return 0;
            if (info[0] > capacity || edges.getSize() == 1) {
                capacity = info[0];
                edges.resize(size_t(n)*capacity);
            }
        }
        // Always recompute edge geometry, even when reusing a buffered list.
        // Resize and replay before evaluating any triples if the list overflows.
        for (;;) {
            cu.clearBuffer(status);
            void* args[] = {&cu.getPosq().getDevicePointer(), &correction, &order,
                            &molecules.getDevicePointer(), &n, &lx, &ly, &lz, &rc2, &start, &invWidth,
                            &capacity, &edges.getDevicePointer(), &sizes.getDevicePointer(), &status.getDevicePointer(),
                            &list.counts, &list.atoms, &list.stride, &inverse};
            cu.executeKernel(build, args, n*32, blockSize);
            status.download(info);
            if (info[1])
                throw OpenMMException("ATM: overlapping sites or nonfinite geometry");
            if (info[0] <= capacity)
                break;
            capacity = std::min(n, std::max(2*capacity, info[0]));
            edges.resize(size_t(n)*capacity);
        }
        if (info[0] < 2)
            return 0;
        void* args[] = {&edges.getDevicePointer(), &sizes.getDevicePointer(), &capacity, info, &n,
                        &order, &types.getDevicePointer(), &c9.getDevicePointer(), &scale,
                        &rc2, &start, &invWidth, &stride, &f, &e, &triples.getDevicePointer()};
        // The warp kernel handles larger rows without truncation.
        bool rows = p.rowKernel == 1 && info[0] <= rowCapacity;
        int threads = rows ? 256 : blockSize;
        int blocks = std::min<long long>(cu.getNumThreadBlocks(), cu.getEnergyBuffer().getSize()/(threads/32));
        int work = std::min<long long>(blocks*threads, rows ? 1LL*n*threads : 32LL*n*info[0]);
        cu.executeKernel(rows ? rowsKernel : evaluateKernel, args, work, threads);
        return 0; // The kernel adds directly into OpenMM's force and energy buffers.
    }
};

std::unique_ptr<Engine> cudaEngine(const Parameters& p, ContextImpl& context) {
    auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
    if (data.contexts.size() != 1)
        throw OpenMMException("ATM supports one GPU per Context");
    return std::make_unique<CudaEngine>(p, *data.contexts.front());
}
}
