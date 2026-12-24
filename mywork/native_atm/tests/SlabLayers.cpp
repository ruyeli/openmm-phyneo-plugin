// Offline energy decomposition for the slab PDBs. For rc < min(L)/3
// each edge can use its own nearest image. Allocate a third to each molecule.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>
#include <omp.h>

struct Atom {
    double x[3];
    int type;
    int molecule;
};

struct Edge {
    int j;
    double r;
};

static double distance(const Atom& a, const Atom& b, const double* length) {
    double rr = 0;
    for (int d = 0; d < 3; ++d) {
        double r = a.x[d]-b.x[d];
        r -= length[d]*std::nearbyint(r/length[d]);
        rr += r*r;
    }
    return std::sqrt(rr);
}

static double weight(double r, double cutoff) {
    double z = std::max(0., (r-cutoff+0.1)*10);
    return 1-z*z*z*(10-15*z+6*z*z);
}

int main() {
    const double cutoffs[] = {0.9, 1.0, 1.2};
    int n, nm;
    double length[3], c9[64];
    if (!(std::cin >> n >> nm) || nm <= 0 || n != 20*nm)
        return 1;
    for (double& l : length)
        if (!(std::cin >> l) || l <= 3*cutoffs[2])
            return 1;
    for (double& c : c9)
        if (!(std::cin >> c) || c <= 0)
            return 1;
    std::vector<Atom> atoms(n);
    for (auto& a : atoms) {
        for (double& x : a.x)
            if (!(std::cin >> x))
                return 1;
        if (!(std::cin >> a.type >> a.molecule) || a.type < 0 || a.type >= 4 ||
            a.molecule < 0 || a.molecule >= nm)
            return 1;
    }
    const int nt = omp_get_max_threads();
    std::vector<std::vector<double>> parts(nt, std::vector<double>(nm*3));
    #pragma omp parallel
    {
        auto& energies = parts[omp_get_thread_num()];
        std::vector<Edge> neighbors;
        #pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n; ++i) {
            const Atom& a = atoms[i];
            neighbors.clear();
            for (int j = i+1; j < n; ++j) {
                const Atom& b = atoms[j];
                if (a.molecule == b.molecule)
                    continue;
                double r = distance(a, b, length);
                if (r < cutoffs[2])
                    neighbors.push_back({j, r});
            }
            for (size_t j = 0; j < neighbors.size(); ++j) {
                const Atom& b = atoms[neighbors[j].j];
                double x = neighbors[j].r;
                for (size_t k = j+1; k < neighbors.size(); ++k) {
                    const Atom& c = atoms[neighbors[k].j];
                    if (b.molecule == c.molecule)
                        continue;
                    double y = neighbors[k].r, z = distance(b, c, length);
                    if (z >= cutoffs[2])
                        continue;
                    double ca = (x*x+y*y-z*z)/(2*x*y);
                    double cb = (x*x+z*z-y*y)/(2*x*z);
                    double cc = (y*y+z*z-x*x)/(2*y*z);
                    double r = x*y*z;
                    double third = c9[16*a.type+4*b.type+c.type]*(1+3*ca*cb*cc)/(3*r*r*r);
                    for (int q = 0; q < 3; ++q) {
                        double rc = cutoffs[q];
                        if (std::max({x,y,z}) >= rc)
                            continue;
                        double e = third*weight(x,rc)*weight(y,rc)*weight(z,rc);
                        energies[3*a.molecule+q] += e;
                        energies[3*b.molecule+q] += e;
                        energies[3*c.molecule+q] += e;
                    }
                }
            }
        }
    }
    std::cout << std::setprecision(17);
    for (int i = 0; i < nm*3; ++i) {
        double sum = 0;
        for (const auto& v : parts)
            sum += v[i];
        std::cout << sum << (i%3 == 2 ? '\n' : ' ');
    }
}
