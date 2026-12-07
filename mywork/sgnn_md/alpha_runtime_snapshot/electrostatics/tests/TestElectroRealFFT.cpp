// Compare both FFT paths in the same binary, including nonzero octopoles.
#include "openmm/Context.h"
#include "openmm/PhyNEOForce.h"
#include "openmm/Platform.h"
#include "openmm/State.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using namespace OpenMM;
using namespace std;
extern "C" void registerPhyNEOCudaKernelFactories();

struct Result {
    double energy;
    vector<Vec3> forces, dipoles;
};

static Result evaluate(bool complex, int mode, const int* grid, double length, const string& precision) {
    System system;
    // Initially triclinic selects the retained complex path. A triclinic CUDA
    // Context can subsequently use a rectangular box, so physical inputs match.
    system.setDefaultPeriodicBoxVectors(Vec3(4, 0, 0), Vec3(complex ? .1 : 0, 4, 0), Vec3(0, 0, 4));
    PhyNEOForce* force = new PhyNEOForce();
    system.addForce(force);
    force->setNonbondedMethod(PhyNEOForce::PME);
    force->setCutoffDistance(.6);
    force->setPMEParameters(4.864038443120719, grid[0], grid[1], grid[2]);
    force->setPolarizationType(mode == 3 ? PhyNEOForce::Mutual : PhyNEOForce::PolarizationType(mode));
    force->setMutualInducedMaxIterations(mode == 3 ? 0 : 1000);
    force->setMutualInducedTargetEpsilon(1e-7);
    vector<double> scales(6, 1);
    force->setMultipoleScaleFactors(scales, scales, scales);
    vector<Vec3> positions;
    for (int i = 0; i < 36; ++i) {
        system.addParticle(12.0);
        positions.push_back(Vec3(.3+.43*(i%3), .4+.46*((i/3)%3), .2+.49*(i/9)));
        double sign = (i%2 == 0 ? 1 : -1);
        force->addMultipole(.1*sign, {.001*sign, -.002*sign, .001*sign},
            {1e-5, 0, 2e-5, 0, 0, -3e-5},
            {1e-7, 0, -5e-8, 0, 0, 0, 0, -5e-8, 0, 0},
            PhyNEOForce::NoAxisType, -1, -1, -1, .4, {.0005, .0005, .0005});
    }
    VerletIntegrator integrator(.001);
    Context context(system, integrator, Platform::getPlatformByName("CUDA"), {{"Precision", precision}});
    context.setPeriodicBoxVectors(Vec3(length, 0, 0), Vec3(0, length, 0), Vec3(0, 0, length));
    context.setPositions(positions);
    State state = context.getState(State::Energy | State::Forces);
    Result result{state.getPotentialEnergy(), state.getForces(), {}};
    force->getInducedDipoles(context, result.dipoles);
    return result;
}

static void close(double a, double b, double tolerance) {
    if (!isfinite(a) || !isfinite(b) || abs(a-b) > tolerance)
        throw runtime_error("Real/complex mismatch: "+to_string(a-b));
}

int main(int argc, char** argv) {
    try {
        string precision = argc > 1 ? argv[1] : "double";
        bool mixed = precision == "mixed";
        // Predeclared FP32 tolerances; double regression remains unchanged.
        double energyTolerance = mixed ? 1e-3 : 1e-8;
        double forceTolerance = mixed ? 1e-3 : 1e-7;
        double dipoleTolerance = mixed ? 1e-7 : 1e-10;
        registerPhyNEOCudaKernelFactories();
        int grids[][3] = {{24, 24, 24}, {27, 25, 21}};
        for (auto& grid : grids) for (int mode = 0; mode < 4; ++mode) for (double length : {4.0, 4.04}) {
            Result real = evaluate(false, mode, grid, length, precision);
            Result complex = evaluate(true, mode, grid, length, precision);
            double maxForce=0, maxDipole=0;
            close(real.energy, complex.energy, energyTolerance);
            for (int i = 0; i < real.forces.size(); ++i) for (int k = 0; k < 3; ++k) {
                close(real.forces[i][k], complex.forces[i][k], forceTolerance);
                close(real.dipoles[i][k], complex.dipoles[i][k], dipoleTolerance);
                maxForce=max(maxForce,abs(real.forces[i][k]-complex.forces[i][k]));
                maxDipole=max(maxDipole,abs(real.dipoles[i][k]-complex.dipoles[i][k]));
            }
            cout << "PASS " << grid[0] << "," << grid[1] << "," << grid[2]
                 << " mode " << mode << " box " << length << " precision " << precision
                 << " dE " << real.energy-complex.energy << " max_dF " << maxForce << " max_dU " << maxDipole << endl;
        }
        return 0;
    }
    catch (exception& e) { cerr << e.what() << endl; return 1; }
}
