#include "Geometry.h"
#include <iostream>
#include <stdexcept>

using namespace atm;

static void check(double a, double b, double tol) {
    if (!std::isfinite(a) || std::abs(a-b) > tol)
        throw std::runtime_error("ATM analytic check failed");
}

int main() {
    auto side = radial(1, 2, 0);
    check(triangle<false>(side, side, side, 1).energy, 1.375, 1e-14);
    check(triangle<false>(side, side, radial(4, 2, 0), 1).energy, -0.25, 1e-14);
    check(radial(1, 0.8, 5).h, 0, 1e-14);
    check(radial(1, 0.8, 5).dh, 0, 1e-14);
    auto value = [](double x, double y, double z) {
        return triangle<true>(radial(x, .7, 10), radial(y, .7, 10), radial(z, .7, 10), 1e-6);
    };
    double x = .55, y = .61, z = .32, h = 1e-6;
    auto t = value(x, y, z);
    check(t.fx, (value(x+h,y,z).energy-value(x-h,y,z).energy)/h, 1e-11);
    check(t.fy, (value(x,y+h,z).energy-value(x,y-h,z).energy)/h, 1e-11);
    check(t.fz, (value(x,y,z+h).energy-value(x,y,z-h).energy)/h, 1e-11);
    std::cout << "Passed ATM signs, switch endpoint and all three derivatives\n";
}
