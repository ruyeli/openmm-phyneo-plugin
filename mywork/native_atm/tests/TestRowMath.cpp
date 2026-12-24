#include "RowMath.h"
#include <cmath>
#include <stdexcept>

int main() {
    // The third edge can round to the same float from either side of rc.
    // Use the original doubles whenever the float decision could change.
    for (double rc : {0.9, 1.0, 1.2}) {
        double cut = rc*rc;
        for (int k = -500; k <= 500; ++k) {
            const double a = -.37*rc;
            const double b = .63*rc + k*1.e-8;
            float dx = float(b)-float(a);
            float r2 = dx*dx;
            if (!atm::needsExactDifference(r2, float(cut)) && ((r2 < float(cut)) != ((b-a)*(b-a) < cut)))
                throw std::runtime_error("Rounding changed ATM cutoff membership");
        }
        if (!atm::needsExactDifference(float(cut), float(cut)) ||
            !atm::needsExactDifference(0.f, float(cut)) ||
            atm::needsExactDifference(float(.7*cut), float(cut)) ||
            atm::needsExactDifference(float(1.2*cut), float(cut)))
            throw std::runtime_error("Unexpected ATM precision guard");
    }
}
