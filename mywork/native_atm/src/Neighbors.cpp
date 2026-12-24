#include "Neighbors.h"
#include "CellGrid.h"
#include <openmm/OpenMMException.h>
#include <openmm/cuda/CudaNonbondedUtilities.h>

using namespace OpenMM;
namespace atm {
namespace {
constexpr int blockSize = 128;
struct Status {
    int maxOuter, maxInner;
    long long totalOuter, totalInner;
};
static_assert(sizeof(Status) == 6*sizeof(int), "Neighbor status layout");
}
void Neighbors::Rows::init(CudaContext& cu, int n, int capacity) {
    stride = std::min(n, capacity);
    sizes.initialize<int>(cu, n, "neighborSizes");
    atoms.initialize<int>(cu, size_t(n)*stride, "neighborIndices");
}

bool Neighbors::Rows::grow(int required) {
    if (required <= stride)
        return false;
    if (required >= (int)sizes.getSize())
        throw OpenMMException("ATM: duplicate neighbors in a row");
    stride = std::min(int(sizes.getSize()), std::max(required, 2*stride));
    atoms.resize(size_t(stride)*sizes.getSize());
    return true;
}

PairList Neighbors::Rows::view() {
    return {reinterpret_cast<const int*>(sizes.getDevicePointer()),
            reinterpret_cast<const int*>(atoms.getDevicePointer()), stride};
}

Neighbors::Neighbors(const Parameters& params, CudaContext& cu, CUmodule module) :
        p(params), cu(cu), cellCapacity(std::min(p.n, 256)) {
    positions.initialize(cu, p.n, 4*sizeof(double), "neighborPositions");
    reference.initialize(cu, p.n, 4*sizeof(double), "neighborReference");
    inverse.initialize<int>(cu, p.n, "neighborInverse");
    status.initialize<int>(cu, 6, "neighborStatus");
    outer.init(cu, p.n, 512);
    if (p.search == Search::Split || p.search == Search::Tiles)
        inner.init(cu, p.n, 256);
    if (p.search == Search::Tiles) {
        auto& nb = cu.getNonbondedUtilities();
        // OpenMM prepares the active groups' tiles before any ForceImpl.
        // Request a conservative radius for either consumer, including
        // dispersion-only calls. No interaction energy is registered here.
        for (int group : {p.group, p.pairGroup})
            nb.addInteraction(true, true, false, p.cutoff+p.skin+1.e-4, {}, "", group, true, false);
        listFromTiles = cu.getKernel(module, "listFromTiles");
        summarizeRows = cu.getKernel(module, "summarizeRows");
    }
    checkMotion = cu.getKernel(module, "checkMotion");
    binAtoms = cu.getKernel(module, "binAtoms");
    listFromCells = cu.getKernel(module, "listFromCells");
    cellCounts.initialize<int>(cu, 1, "neighborCellSizes");
    cellAtoms.initialize<int>(cu, 1, "neighborCells");
}

void Neighbors::buildCells(std::array<double, 3>& box) {
    const double radius = (p.cutoff+p.skin)*(1+1e-12);
    double outer2 = radius*radius;
    double inner2 = std::pow(p.pairCutoff+p.skin, 2);
    int n = p.n;
    auto grid = cellGrid(box.data(), radius, n);
    size_t cells = size_t(grid[0])*grid[1]*grid[2];
    if (cells > cellCounts.getSize())
        cellCounts.resize(cells);
    Status result;
    for (;;) {
        if (cells*cellCapacity > cellAtoms.getSize())
            cellAtoms.resize(cells*cellCapacity);
        cu.clearBuffer(status);
        cu.clearBuffer(cellCounts);
        void* args[] = {&positions.getDevicePointer(), &n, box.data(), grid.data(), &cellCapacity,
                        &cellCounts.getDevicePointer(), &cellAtoms.getDevicePointer(), &status.getDevicePointer()};
        cu.executeKernel(binAtoms, args, n, blockSize);
        status.download(&result);
        if (result.maxOuter <= cellCapacity)
            break;
        cellCapacity = std::min(n, std::max(2*cellCapacity, result.maxOuter));
        ++counters[5];
    }
    for (;;) {
        cu.clearBuffer(status);
        CUdeviceptr smallSizes = inner.stride ? inner.sizes.getDevicePointer() : 0;
        CUdeviceptr smallRows = inner.stride ? inner.atoms.getDevicePointer() : 0;
        void* args[] = {&positions.getDevicePointer(), &n, box.data(), grid.data(), &cellCapacity,
                        &cellCounts.getDevicePointer(), &cellAtoms.getDevicePointer(), &outer2, &inner2,
                        &outer.stride, &outer.sizes.getDevicePointer(), &outer.atoms.getDevicePointer(),
                        &inner.stride, &smallSizes, &smallRows, &reference.getDevicePointer(), &status.getDevicePointer()};
        cu.executeKernel(listFromCells, args, n*32, blockSize);
        status.download(&result);
        bool grow = outer.grow(result.maxOuter);
        if (!inner.grow(result.maxInner) && !grow)
            break;
        ++counters[5];
    }
    counters[3] = result.totalOuter;
    counters[4] = p.search == Search::Cell ? 0 : (inner.stride ? result.totalInner : result.totalOuter);
}

bool Neighbors::buildTiles(std::array<double, 3>& box) {
    auto& nb = cu.getNonbondedUtilities();
    if (nb.getMaxCutoffDistance() < p.cutoff+p.skin)
        throw OpenMMException("ATM: insufficient OpenMM neighbor cutoff");
    auto& tiles = nb.getInteractingTiles();
    auto& exclusions = nb.getExclusionTiles();
    std::vector<unsigned int> count;
    nb.getInteractionCount().download(count);
    if (count.empty() || (count.size() > 1 && count[1]))
        throw OpenMMException("ATM: expected the OpenMM tiled list without single pairs");
    if (count[0] > tiles.getSize()) {
        // OpenMM will resize and repeat this force evaluation. Never read
        // beyond the current buffers or publish a truncated neighbor list.
        ++counters[6];
        buildCells(box);
        return false;
    }
    int n = p.n, regular = count[0], special = exclusions.getSize();
    double outer2 = std::pow(p.cutoff+p.skin, 2), inner2 = std::pow(p.pairCutoff+p.skin, 2);
    Status result;
    for (;;) {
        cu.clearBuffer(outer.sizes);
        cu.clearBuffer(inner.sizes);
        cu.clearBuffer(status);
        void* args[] = {&positions.getDevicePointer(), &cu.getAtomIndexArray().getDevicePointer(), &n,
                        box.data(), &regular, &tiles.getDevicePointer(), &nb.getInteractingAtoms().getDevicePointer(),
                        &special, &exclusions.getDevicePointer(), &outer2, &inner2,
                        &outer.stride, &outer.sizes.getDevicePointer(), &outer.atoms.getDevicePointer(),
                        &inner.stride, &inner.sizes.getDevicePointer(), &inner.atoms.getDevicePointer()};
        cu.executeKernel(listFromTiles, args, (regular+special)*32, blockSize);
        void* sum[] = {&positions.getDevicePointer(), &reference.getDevicePointer(), &n,
                       &outer.sizes.getDevicePointer(), &inner.sizes.getDevicePointer(), &status.getDevicePointer()};
        cu.executeKernel(summarizeRows, sum, n, blockSize);
        status.download(&result);
        bool grow = outer.grow(result.maxOuter);
        if (!inner.grow(result.maxInner) && !grow)
            break;
        ++counters[5];
    }
    counters[3] = result.totalOuter;
    counters[4] = result.totalInner;
    return true;
}

PairList Neighbors::update(const Vec3& lengths, bool forDispersion) {
    ++counters[forDispersion ? 2 : 1];
    std::array<double, 3> box{lengths[0], lengths[1], lengths[2]};
    for (double length : box)
        if (!std::isfinite(length) || length <= 2*p.cutoff)
            throw OpenMMException("ATM: invalid box for neighbor search");
    // Never infer validity from the integrator step number. A minimizer,
    // restore or barostat may change coordinates repeatedly on the same step.
    int n = p.n;
    CUdeviceptr correction = cu.getUseMixedPrecision() ? cu.getPosqCorrection().getDevicePointer() : 0;
    // Leave a small margin for the dispersion kernel's FP32 cutoff.
    double skin = p.search == Search::Cell ? p.skin : std::max(0., p.skin-1.e-4);
    double threshold = valid && box == savedBox ? .25*skin*skin : 0.;
    cu.clearBuffer(status);
    void* args[] = {&cu.getPosq().getDevicePointer(), &correction, &cu.getAtomIndexArray().getDevicePointer(),
                    &n, box.data(), &threshold, &reference.getDevicePointer(), &positions.getDevicePointer(),
                    &inverse.getDevicePointer(), &status.getDevicePointer()};
    cu.executeKernel(checkMotion, args, n, blockSize);
    Status result;
    status.download(&result);
    if (result.maxInner)
        throw OpenMMException("ATM: nonfinite neighbor coordinates");
    if (!threshold || result.maxOuter) {
        valid = false;
        if (p.search == Search::Tiles)
            valid = buildTiles(box);
        else {
            buildCells(box);
            valid = true;
        }
        ++counters[0];
        savedBox = box;
    }
    return forDispersion && inner.stride ? inner.view() : outer.view();
}
}
