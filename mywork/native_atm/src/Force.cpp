#include "Engine.h"
#include <openmm/Force.h>
#include <openmm/OpenMMException.h>
#include <openmm/System.h>
#include <openmm/internal/ForceImpl.h>
#include <cmath>
#include <utility>

using namespace OpenMM;

namespace atm {
constexpr const char* scaleName = "phyneo_atm_scale";

class ATMForce final : public Force {
public:
    Parameters params;
    explicit ATMForce(Parameters p) : params(std::move(p)) {
        setName("PhyNEO Axilrod-Teller-Muto");
    }
    bool usesPeriodicBoundaryConditions() const override { return params.periodic; }
    long long count(Context& context) const;
    void stats(Context& context, long long* out) const;
protected:
    ForceImpl* createImpl() const override;
};

class ATMImpl final : public ForceImpl {
    const ATMForce& owner;
    std::unique_ptr<Engine> engine;
public:
    explicit ATMImpl(const ATMForce& owner) : owner(owner) {}
    const Force& getOwner() const override { return owner; }
    long long count() const { return engine->count(); }
    void stats(long long* out) const { engine->stats(out); }
    PairList pairs(const Vec3& box, double cutoff, int group) {
        const auto& p = owner.params;
        if (p.search < Search::Shared || p.pairGroup != group || p.pairCutoff != cutoff)
            throw OpenMMException("Shared dispersion requires matching ATM search, cutoff and force group");
        auto list = engine->pairs(box);
        if (!list.counts || !list.atoms)
            throw OpenMMException("Shared dispersion list unavailable");
        return list;
    }
    std::map<std::string, double> getDefaultParameters() override {
        return {{scaleName, owner.params.scale}};
    }
    std::vector<std::string> getKernelNames() override { return {}; }
    void initialize(ContextImpl& context) override {
        if (owner.params.n != context.getSystem().getNumParticles())
            throw OpenMMException("ATM: system size changed");
        const auto& name = context.getPlatform().getName();
        if (name == "CUDA")
            engine = cudaEngine(owner.params, context);
        else if (name == "Reference" || name == "CPU")
            engine = referenceEngine(owner.params);
        else
            throw OpenMMException("ATM supports Reference, CPU and CUDA");
    }
    double calcForcesAndEnergy(ContextImpl& context, bool forces, bool energy, int groups) override {
        if (!(groups & (1u << owner.getForceGroup())) || !(forces || energy))
            return 0;
        Vec3 box;
        if (owner.params.periodic) {
            Vec3 a, b, c;
            context.getPeriodicBoxVectors(a, b, c);
            if (a[1] || a[2] || b[0] || b[2] || c[0] || c[1])
                throw OpenMMException("ATM requires an orthorhombic periodic box");
            box = Vec3(a[0], b[1], c[2]);
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(box[i]) || box[i] <= 2*owner.params.cutoff)
                    throw OpenMMException("ATM: box lengths must exceed twice the cutoff");
        }
        double scale = context.getParameter(scaleName);
        if (!std::isfinite(scale))
            throw OpenMMException("ATM scale must be finite");
        return engine->evaluate(context, box, scale, forces, energy);
    }
};

ForceImpl* ATMForce::createImpl() const { return new ATMImpl(*this); }
long long ATMForce::count(Context& context) const {
    return static_cast<ATMImpl&>(getImplInContext(context)).count();
}
void ATMForce::stats(Context& context, long long* out) const {
    static_cast<ATMImpl&>(getImplInContext(context)).stats(out);
}

PairList dispersionNeighbors(ContextImpl& context, double cutoff, int group) {
    Vec3 a, b, c;
    context.getPeriodicBoxVectors(a, b, c);
    if (a[1] || a[2] || b[0] || b[2] || c[0] || c[1])
        throw OpenMMException("Shared dispersion requires an orthorhombic periodic box");
    for (auto* impl : context.getForceImpls())
        if (auto* atm = dynamic_cast<ATMImpl*>(impl))
            return atm->pairs(Vec3(a[0], b[1], c[2]), cutoff, group);
    throw OpenMMException("No ATM provider in this Context");
}
}

// Construction and diagnostics only. OpenMM calls the C++ ForceImpl directly during MD.
static thread_local std::string lastError;
extern "C" const char* atm_last_error() { return lastError.c_str(); }

extern "C" int atm_add_force_v4(System* system, int n, const int* types, const int* molecules,
                                const double* c9, double scale, double rc, double rs,
                                int periodic, int group, int mixedArithmetic, int search, double skin,
                                double pairCutoff, int pairGroup, int rowKernel) {
    try {
        if (!system || n <= 0 || n != system->getNumParticles() || group < 0 || group > 31 ||
            !std::isfinite(scale) || !(rs >= 0 && rs <= rc && rc > 0) ||
            (periodic && !std::isfinite(rc)))
            throw OpenMMException("Invalid ATM parameters");
        if (search < 0 || search > int(atm::Search::Tiles) ||
            (search && (!periodic || !(skin > 0) || !std::isfinite(rc+skin))) ||
            (search >= int(atm::Search::Shared) &&
             (!(pairCutoff > 0 && pairCutoff <= rc) || pairGroup == group || pairGroup < 0 || pairGroup > 31)))
            throw OpenMMException("Invalid ATM neighbor settings");
        if (rowKernel && (!mixedArithmetic || !periodic || !search || (rowKernel != 1 && rowKernel != 2)))
            throw OpenMMException("ATM row kernel requires mixed arithmetic and a buffered periodic search");
        for (int i = 0; i < n; ++i)
            if (types[i] < 0 || types[i] >= 4 || molecules[i] < 0)
                throw OpenMMException("Invalid ATM atom type or molecule ID");
        for (int i = 0; i < 64; ++i)
            if (!std::isfinite(c9[i]) || c9[i] <= 0)
                throw OpenMMException("Invalid C9 table");
        atm::Parameters params{n, {types, types+n}, {molecules, molecules+n}, {c9, c9+64},
                               scale, rc, rs, rs < rc ? 1/(rc-rs) : 0., periodic != 0, mixedArithmetic != 0,
                               atm::Search(search), skin, pairCutoff, group, pairGroup, rowKernel};
        auto force = std::make_unique<atm::ATMForce>(std::move(params));
        force->setForceGroup(group);
        int index = system->addForce(force.get());
        force.release();
        return index;
    } catch (const std::exception& e) {
        lastError = e.what();
        return -1;
    }
}

extern "C" int atm_add_force_v3(System* system, int n, const int* types, const int* molecules,
                                const double* c9, double scale, double rc, double rs,
                                int periodic, int group, int mixedArithmetic, int search, double skin,
                                double pairCutoff, int pairGroup) {
    return atm_add_force_v4(system, n, types, molecules, c9, scale, rc, rs, periodic, group,
                            mixedArithmetic, search, skin, pairCutoff, pairGroup, 0);
}

extern "C" int atm_add_force_v2(System* system, int n, const int* types, const int* molecules,
                                const double* c9, double scale, double rc, double rs,
                                int periodic, int group, int mixedArithmetic) {
    return atm_add_force_v3(system, n, types, molecules, c9, scale, rc, rs, periodic, group,
                            mixedArithmetic, 0, .2, .7, 30);
}

extern "C" int atm_search_stats(Context* context, int forceIndex, long long* out) {
    try {
        const auto& force = context->getSystem().getForce(forceIndex);
        dynamic_cast<const atm::ATMForce&>(force).stats(*context, out);
        return 0;
    } catch (const std::exception& e) {
        lastError = e.what();
        return -1;
    }
}

// Keep the original double-arithmetic entry point for callers built against v1.
extern "C" int atm_add_force(System* system, int n, const int* types, const int* molecules,
                             const double* c9, double scale, double rc, double rs, int periodic, int group) {
    return atm_add_force_v2(system, n, types, molecules, c9, scale, rc, rs, periodic, group, 0);
}

extern "C" long long atm_last_count(Context* context, int forceIndex) {
    try {
        const auto& force = context->getSystem().getForce(forceIndex);
        return dynamic_cast<const atm::ATMForce&>(force).count(*context);
    } catch (const std::exception& e) {
        lastError = e.what();
        return -1;
    }
}
