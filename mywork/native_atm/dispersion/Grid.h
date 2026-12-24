#pragma once
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace NativeDispersion {
using Mesh = std::array<int, 3>;

inline double ewaldAlpha(double cutoff, double tolerance) {
    if (!(tolerance > 0 && tolerance < .5 && cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("Invalid dispersion cutoff or tolerance");
    return std::sqrt(-std::log(2*tolerance))/cutoff;
}

// Keep transforms divisible by four and avoid large prime factors.
constexpr int alignment = 4;
inline bool supportedLength(int n) {
    if (n < 6 || n%alignment != 0)
        return false;
    for (int factor : {2, 3, 5, 7})
        while (n%factor == 0)
            n /= factor;
    return n == 1;
}

// Round the archived dispersion estimate upwards on each axis. Depend only
// on the current lengths, including for a rejected trial or checkpoint load.
inline Mesh meshForBox(const double* lengths, double alpha, double tolerance) {
    Mesh mesh;
    long long total = 1;
    const double factor = std::pow(tolerance, .2);
    for (int k = 0; k < 3; ++k) {
        const double lower = std::ceil(2*alpha*lengths[k]/3/factor);
        if (!(lower >= 1 && lower <= 4096))
            throw std::invalid_argument("Dispersion mesh dimension outside supported range");
        int n = ((int(lower)+alignment-1)/alignment)*alignment;
        while (n <= 4096 && !supportedLength(n))
            n += alignment;
        total *= n;
        if (n > 4096 || total > std::numeric_limits<int>::max())
            throw std::invalid_argument("Dispersion mesh too large");
        mesh[k] = n;
    }
    return mesh;
}
}
