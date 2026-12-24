// Shared by the host and the runtime-compiled OpenMM CUDA kernel.
// X,Y,Z are squared edge lengths. No angles or divisions by the switch.
#ifndef ATM_INLINE
#include <cmath>
using std::sqrt;
#define ATM_INLINE inline
#define ATM_LOCAL_TYPE double
#endif
namespace atm {
using Scalar = ATM_LOCAL_TYPE;
struct Radial {
    Scalar r2, inv, h, dh;
};

ATM_INLINE Radial radial(Scalar r2, Scalar start, Scalar invWidth) {
    Scalar inv = Scalar(1)/r2;
    Scalar r = sqrt(r2);
    Scalar inv3 = inv/r;
    Scalar s = 1, ds = 0;
    if (r > start && invWidth > 0) {
        Scalar z = (r-start)*invWidth;
        Scalar w = 1-z;
        // Evaluate from the nearer end to avoid cancellation near the cutoff.
        s = z < Scalar(0.5) ? 1-z*z*z*(10-z*(15-6*z)) : w*w*w*(10-w*(15-6*w));
        ds = -15*z*z*w*w*invWidth/r;
    }
    return {r2, inv, s*inv3, (ds-Scalar(1.5)*s*inv)*inv3};
}

struct Term {
    Scalar energy, fx, fy, fz;
};

template<bool Forces>
ATM_INLINE Term triangle(const Radial& x, const Radial& y, const Radial& z, Scalar c9) {
    Scalar u = x.r2+y.r2-z.r2;
    Scalar v = x.r2+z.r2-y.r2;
    Scalar w = y.r2+z.r2-x.r2;
    Scalar p = u*v*w;
    Scalar t = Scalar(0.375)*x.inv*y.inv*z.inv;
    Scalar angular = 1+t*p;
    Scalar h = c9*x.h*y.h*z.h;
    Term term = {h*angular, 0, 0, 0};
    if (Forces) {
        // Twice dE/dX, dE/dY, dE/dZ. Multiply by the edge vectors for forces.
        Scalar a = 2*c9*angular;
        Scalar b = 2*h*t;
        term.fx = a*x.dh*y.h*z.h + b*(v*w+u*w-u*v-p*x.inv);
        term.fy = a*x.h*y.dh*z.h + b*(v*w-u*w+u*v-p*y.inv);
        term.fz = a*x.h*y.h*z.dh + b*(u*w+u*v-v*w-p*z.inv);
    }
    return term;
}
}
