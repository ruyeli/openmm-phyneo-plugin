#include "Engine.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
using namespace NativeDispersion;

static void close(double a, double b, double tolerance) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a-b)>tolerance)
        throw std::runtime_error("FFT regression mismatch: "+std::to_string(a-b));
}
int main(int argc, char** argv) {
    try {
        bool mixed=argc>1 && std::string(argv[1])=="mixed";
        double etol=mixed ? 1e-5 : 1e-8, ftol=mixed ? 1e-4 : 1e-7;
        double maxE=0,maxF=0,maxFD=0;
        if (cudaSetDevice(0)!=cudaSuccess) throw std::runtime_error("CUDA device unavailable");
        std::mt19937 random(2026);
        std::uniform_real_distribution<double> uniform(.05,.95);
        int grids[][3]={{6,6,6},{7,6,9},{16,18,20},{17,19,21},{17,18,21}};
        for (auto& grid : grids) for (int component=-1;component<3;component++) {
            Parameters p; p.n=13; p.cutoff=.6; p.alpha=4.864038443120719;
            std::copy(grid,grid+3,p.grid);
            double box[]={2.1,2.5,2.9};
            std::vector<double> x(3*p.n),fc(x.size()),fg(x.size()),scratch(x.size());
            for (int i=0;i<p.n;i++) for (int c=0;c<3;c++) {
                x[3*i+c]=uniform(random)*box[c];
                p.q.push_back(component==-1 || component==c ? .01*std::pow(.1,c)*uniform(random) : 0);
            }
            std::unique_ptr<Engine> cpu(createCpu(p)),gpu(mixed ? createCudaMixed(p) : createCuda(p));
            double ec=cpu->evaluate(x.data(),box,fc.data()),eg=gpu->evaluate(x.data(),box,fg.data());
            close(ec,eg,etol);
            maxE=std::max(maxE,std::abs(ec-eg));
            for (size_t i=0;i<x.size();i++) {
                close(fc[i],fg[i],ftol);
                maxF=std::max(maxF,std::abs(fc[i]-fg[i]));
            }
            for (int k=0;k<3;k++) {
                double original=x[k],h=mixed ? 1e-3 : 1e-6;
                x[k]=original+h; double plus=gpu->evaluate(x.data(),box,scratch.data());
                x[k]=original-h; double minus=gpu->evaluate(x.data(),box,scratch.data());
                x[k]=original; close(fg[k],-(plus-minus)/(2*h),mixed ? 5e-3 : 1e-6);
                maxFD=std::max(maxFD,std::abs(fg[k]+(plus-minus)/(2*h)));
            }
            x[0]+=box[0]; close(eg,gpu->evaluate(x.data(),box,scratch.data()),etol);
            for (size_t i=0;i<x.size();i++) close(fg[i],scratch[i],ftol);
            for (double& v : box) v*=.97;
            close(cpu->evaluate(x.data(),box,fc.data()),gpu->evaluate(x.data(),box,fg.data()),etol);
            for (size_t i=0;i<x.size();i++) close(fc[i],fg[i],ftol);
            std::cout<<"PASS grid "<<grid[0]<<","<<grid[1]<<","<<grid[2]<<" component "<<component<<std::endl;
        }
        std::cout<<"MAX initial-state dE="<<maxE<<" dF="<<maxF<<" finite_difference="<<maxFD<<std::endl;
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
