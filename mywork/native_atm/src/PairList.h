#pragma once
namespace OpenMM { class ContextImpl; }

namespace atm {
// Borrowed device arrays, in original System order. Each row contains all
// neighbors, including covalently bound atoms. Valid for one force call.
struct PairList {
    const int* counts;
    const int* atoms;
    int stride;
};

PairList dispersionNeighbors(OpenMM::ContextImpl& context, double cutoff, int group);
}
