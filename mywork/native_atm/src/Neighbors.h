#pragma once
#include "Engine.h"
#include <openmm/cuda/CudaContext.h>
#include <algorithm>
#include <array>

namespace atm {
class Neighbors {
    struct Rows {
        OpenMM::CudaArray sizes, atoms;
        int stride = 0;
        void init(OpenMM::CudaContext& cu, int n, int capacity);
        bool grow(int required);
        PairList view();
    };
    const Parameters& p;
    OpenMM::CudaContext& cu;
    OpenMM::CudaArray positions, reference, inverse, status, cellCounts, cellAtoms;
    Rows outer, inner;
    int cellCapacity;
    CUfunction checkMotion, binAtoms, listFromCells, listFromTiles, summarizeRows;
    std::array<double, 3> savedBox = {};
    bool valid = false;
    std::array<long long, 7> counters = {};
    void buildCells(std::array<double, 3>& box);
    bool buildTiles(std::array<double, 3>& box);
public:
    Neighbors(const Parameters& params, OpenMM::CudaContext& cu, CUmodule module);
    PairList update(const OpenMM::Vec3& lengths, bool forDispersion);
    CUdeviceptr getInverse() { return inverse.getDevicePointer(); }
    CUdeviceptr getPositions() { return positions.getDevicePointer(); }
    void stats(long long* out) const { std::copy(counters.begin(), counters.end(), out); }
};
}
