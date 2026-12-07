#include "openmm/Context.h"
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
extern "C" int nd_add_force(void*, int, const double*, const int*, double, double, int);
extern "C" const char* nd_last_error();
extern "C" void registerPlatforms(); // linked libOpenMMCUDA only

struct Result {
    std::vector<double> energies;
    std::vector<Vec3> forces, positions;
};

Result run(const std::string& precision) {
    System system;
    system.addParticle(12.0);
    system.addParticle(12.0);
    system.setDefaultPeriodicBoxVectors(Vec3(2,0,0), Vec3(0,2.2,0), Vec3(0,0,2.4));
    double coefficients[] = {.001, .0001, .000005, .0013, .00012, .000006};
    int grid[] = {16,18,20};
    if(nd_add_force(&system, 2, coefficients, grid, 3.0, .8, 0)<0)
        throw std::runtime_error(nd_last_error());
    VerletIntegrator integrator(.0001);
    std::map<std::string,std::string> properties{{"Precision", precision}};
    Context context(system, integrator, Platform::getPlatformByName("CUDA"), properties);
    const std::vector<Vec3> original{Vec3(.3300000123,.5700000234,.8900000345),
                                     Vec3(.6100000456,.7400000567,.9300000678)};
    context.setPositions(original);
    Result result;
    for(int stage=0;stage<4;stage++) {
        if(stage==1) {
            auto shifted=original;
            for(auto& x:shifted) x[0]+=2;
            context.setPositions(shifted);
        }
        if(stage==2) {
            context.setPositions(original);
            context.setPeriodicBoxVectors(Vec3(2.02,0,0), Vec3(0,2.222,0), Vec3(0,0,2.424));
        }
        if(stage==3) {
            context.setPeriodicBoxVectors(Vec3(2,0,0), Vec3(0,2.2,0), Vec3(0,0,2.4));
            context.setVelocities({Vec3(.01,.02,.03),Vec3(-.02,.01,-.01)});
            integrator.step(5);
        }
        State state=context.getState(State::Energy|State::Forces|State::Positions);
        result.energies.push_back(state.getPotentialEnergy());
        for(auto x:state.getForces()) result.forces.push_back(x);
        for(auto x:state.getPositions()) result.positions.push_back(x);
    }
    return result;
}

int main() {
    try {
        // This test needs only CUDA, not unrelated installed plugin libraries.
        registerPlatforms();
        auto baseline=run("double"), mixed=run("mixed");
        double maxEnergy=0, maxForce=0, maxPosition=0;
        for(size_t i=0;i<baseline.energies.size();i++) {
            if(!std::isfinite(mixed.energies[i])) throw std::runtime_error("Nonfinite mixed energy");
            maxEnergy=std::max(maxEnergy,std::abs(baseline.energies[i]-mixed.energies[i]));
        }
        for(size_t i=0;i<baseline.forces.size();i++) for(int k=0;k<3;k++) {
            maxForce=std::max(maxForce,std::abs(baseline.forces[i][k]-mixed.forces[i][k]));
            maxPosition=std::max(maxPosition,std::abs(baseline.positions[i][k]-mixed.positions[i][k]));
        }
        // This candidate changes force arithmetic to FP32, not only the adapter.
        if(maxEnergy>1e-4 || maxForce>1e-3 || maxPosition>1e-7)
            throw std::runtime_error("Mixed adapter accuracy regression");
        std::cout<<"PASS: double/mixed adapter, image shift, box change, integration; max dE="
                 <<maxEnergy<<" max dF="<<maxForce<<" max dx="<<maxPosition<<std::endl;
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
