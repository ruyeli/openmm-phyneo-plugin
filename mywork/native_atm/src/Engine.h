#pragma once
#include "PairList.h"
#include <openmm/Vec3.h>
#include <openmm/internal/ContextImpl.h>
#include <memory>
#include <vector>

namespace atm {
enum class Search { Scan, Cell, Shared, Split, Tiles };
struct Parameters {
    int n;
    std::vector<int> types, molecules;
    std::vector<double> c9;
    double scale, cutoff, start, invWidth;
    bool periodic, mixedArithmetic;
    Search search = Search::Scan;
    double skin = 0.2;
    double pairCutoff = 0.7;
    int group = 28;
    int pairGroup = 30;
    int rowKernel = 0; // 0 warp, 1 prebuilt rows, 2 fused rows
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual double evaluate(OpenMM::ContextImpl& context, const OpenMM::Vec3& box,
                            double scale, bool forces, bool energy) = 0;
    virtual long long count() const = 0;
    virtual void stats(long long* out) const {}
    virtual PairList pairs(const OpenMM::Vec3&) { return {}; }
};
std::unique_ptr<Engine> referenceEngine(const Parameters& p);
std::unique_ptr<Engine> cudaEngine(const Parameters& p, OpenMM::ContextImpl& context);
}
