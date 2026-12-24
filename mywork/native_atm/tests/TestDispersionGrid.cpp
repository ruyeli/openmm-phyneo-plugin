#include "Grid.h"
#include <stdexcept>
using namespace NativeDispersion;

static void require(bool ok) {
    if (!ok)
        throw std::runtime_error("Dispersion mesh rule failed");
}

int main() {
    const double alpha = ewaldAlpha(.7, 1.e-4);
    double box[3] = {6.68, 6.68, 33.4};
    require(meshForBox(box, alpha, 1.e-4) == Mesh{120,120,588});
    require(supportedLength(112) && supportedLength(560));
    require(supportedLength(100) && !supportedLength(136) && !supportedLength(0));
    for (double rc : {.6, .7, 1.}) {
        for (double tolerance : {1.e-3, 1.e-4, 1.e-5}) {
            const double a = ewaldAlpha(rc, tolerance);
            const double spacing = 3*std::pow(tolerance, .2)/(2*a);
            const Mesh fixed = meshForBox(box, a, tolerance);
            double lengths[] = {box[0], box[1], box[2]};
            int last = 0;
            for (int i = 1; i < 4096; ++i) {
                // Probe both sides of each threshold, including values between slabs.
                for (double offset : {-1.e-8, 1.e-8}) {
                    lengths[2] = (i+offset)*spacing;
                    const Mesh mesh = meshForBox(lengths, a, tolerance);
                    int minimum = offset < 0 ? i : i+1;
                    require(mesh[0] == fixed[0] && mesh[1] == fixed[1]);
                    require(mesh[2] >= minimum && supportedLength(mesh[2]));
                    require(mesh[2] >= last && lengths[2]/mesh[2] <= spacing);
                    for (int k = minimum; k < mesh[2]; ++k)
                        require(!supportedLength(k));
                    last = mesh[2];
                }
            }
            require(last == 4096);
        }
    }
    require(meshForBox(box, alpha, 1.e-4) == Mesh{120,120,588});
    for (double v : {-1., 0., 1.e9, std::numeric_limits<double>::quiet_NaN()}) {
        box[0] = v;
        try {
            meshForBox(box, alpha, 1.e-4);
            require(false);
        } catch (const std::invalid_argument&) {}
        try {
            ewaldAlpha(.7, v);
            require(false);
        } catch (const std::invalid_argument&) {}
    }
    try {
        double huge[3] = {100.,100.,100.};
        meshForBox(huge, alpha, 1.e-4);
        require(false);
    } catch (const std::invalid_argument&) {}
}
