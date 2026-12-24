#include "Engine.h"
#include "Geometry.h"
#include <openmm/OpenMMException.h>
#include <openmm/reference/ReferencePlatform.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
using namespace OpenMM;

namespace atm {
struct Neighbor {
    int atom;
    Vec3 delta;
    Radial edge;
};

class ReferenceEngine final : public Engine {
    const Parameters& p;
    long long triples = 0;
public:
    explicit ReferenceEngine(const Parameters& p) : p(p) {}
    long long count() const override { return triples; }

    double evaluate(ContextImpl& context, const Vec3& box, double scale, bool forces, bool energy) override {
        auto& data = *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        const auto& x = *data.positions;
        const double rc2 = p.cutoff*p.cutoff;
        int nt = std::min(omp_get_max_threads(), p.n);
        std::vector<std::vector<Vec3>> local(nt, std::vector<Vec3>(forces ? p.n : 0));
        long long count = 0;
        double total = 0;
        int bad = 0;
        #pragma omp parallel num_threads(nt) reduction(+:total,count) reduction(|:bad)
        {
            auto& f = local[omp_get_thread_num()];
            std::vector<Neighbor> list;
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < p.n; ++i) {
                list.clear();
                for (int j = i+1; j < p.n; ++j) {
                    if (p.molecules[i] == p.molecules[j])
                        continue;
                    Vec3 d = x[j]-x[i];
                    if (p.periodic)
                        for (int k = 0; k < 3; ++k)
                            d[k] -= box[k]*std::nearbyint(d[k]/box[k]);
                    double r2 = d.dot(d);
                    if (!(r2 > 0 && std::isfinite(r2))) {
                        bad = 1;
                        continue;
                    }
                    if (r2 < rc2)
                        list.push_back({j, d, radial(r2, p.start, p.invWidth)});
                }
                for (size_t a = 0; a < list.size(); ++a) {
                    const auto& j = list[a];
                    for (size_t b = a+1; b < list.size(); ++b) {
                        const auto& k = list[b];
                        if (p.molecules[j.atom] == p.molecules[k.atom])
                            continue;
                        Vec3 d = k.delta-j.delta; // No independent minimum image of jk.
                        double r2 = d.dot(d);
                        if (r2 >= rc2)
                            continue;
                        if (r2 == 0) {
                            bad = 1;
                            continue;
                        }
                        int index = 16*p.types[i]+4*p.types[j.atom]+p.types[k.atom];
                        auto z = radial(r2, p.start, p.invWidth);
                        auto term = forces ? triangle<true>(j.edge, k.edge, z, scale*p.c9[index])
                                           : triangle<false>(j.edge, k.edge, z, scale*p.c9[index]);
                        total += term.energy;
                        ++count;
                        if (forces) {
                            f[i] += j.delta*term.fx + k.delta*term.fy;
                            f[j.atom] += d*term.fz - j.delta*term.fx;
                            f[k.atom] -= k.delta*term.fy + d*term.fz;
                        }
                    }
                }
            }
        }
        if (bad || !std::isfinite(total))
            throw OpenMMException("ATM: overlapping sites or nonfinite geometry");
        if (forces)
            for (auto& f : local)
                for (int i = 0; i < p.n; ++i)
                    (*data.forces)[i] += f[i];
        triples = count;
        return energy ? total : 0;
    }
};

std::unique_ptr<Engine> referenceEngine(const Parameters& p) {
    return std::make_unique<ReferenceEngine>(p);
}
}
