#include "Engine.h"
#include <cuda_runtime_api.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
using namespace NativeDispersion;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static size_t countPairs(const std::vector<double>& x, const double* box, double radius) {
    size_t count = 0;
    for (size_t i = 0; i < x.size()/3; i++) for (size_t j = 0; j < x.size()/3; j++) {
        if (i == j) continue;
        double r2 = 0;
        for (int k = 0; k < 3; k++) {
            double d = x[3*i+k]-x[3*j+k];
            d -= std::nearbyint(d/box[k])*box[k];
            r2 += d*d;
        }
        if (r2 < radius*radius) count++;
    }
    return count;
}

static void compare(const char* label, Engine& cpu, Engine& gpu, const Parameters& p,
                    const std::vector<double>& x, const double* box, size_t expectedBuilds) {
    std::vector<double> fc(x.size()), fg(x.size());
    size_t oldBuilds = gpu.getNeighborListBuildCount();
    double ec = cpu.evaluate(x.data(), box, fc.data());
    double eg = gpu.evaluate(x.data(), box, fg.data());
    require(std::isfinite(ec) && std::isfinite(eg), std::string(label)+": nonfinite energy");
    require(std::abs(ec-eg) < 1e-7, std::string(label)+": energy mismatch "+std::to_string(ec-eg));
    double error = 0;
    for (size_t k = 0; k < fc.size(); k++) {
        require(std::isfinite(fg[k]), std::string(label)+": nonfinite force");
        error = std::max(error, std::abs(fc[k]-fg[k]));
    }
    require(error < 1e-6, std::string(label)+": force mismatch "+std::to_string(error));
    require(gpu.getNeighborListBuildCount() == expectedBuilds, std::string(label)+": wrong rebuild count");
    if (expectedBuilds != oldBuilds)
        require(gpu.getNeighborListPairCount() == countPairs(x, box, (p.cutoff+.2)*(1+1e-12)),
                std::string(label)+": missing/duplicate neighbor pairs");
    std::cout << "PASS " << label << " builds=" << expectedBuilds << " pairs="
              << gpu.getNeighborListPairCount() << " dE=" << eg-ec << " maxDF=" << error << std::endl;
}

int main() {
    try {
        require(cudaSetDevice(0) == cudaSuccess, "CUDA device unavailable");
        Parameters p;
        p.n = 257; p.grid[0] = 16; p.grid[1] = 18; p.grid[2] = 20;
        p.alpha = 4.864038443120719; p.cutoff = .6;
        std::mt19937 random(2026);
        std::uniform_real_distribution<double> uniform(.02, .98);
        for (int i = 0; i < p.n; i++) {
            p.q.push_back(.01+.005*uniform(random));
            p.q.push_back(.002+.001*uniform(random));
            p.q.push_back(.0003+.0001*uniform(random));
        }
        std::unique_ptr<Engine> cpu(createCpu(p)), gpu(createCuda(p));
        double box[3] = {4.2, 3.1, 2.7};
        std::vector<double> x(3*p.n);
        for (int i = 0; i < p.n; i++) for (int k = 0; k < 3; k++) x[3*i+k] = uniform(random)*box[k];
        compare("first build", *cpu, *gpu, p, x, box, 1);
        compare("identical positions reuse", *cpu, *gpu, p, x, box, 1);
        x[0] += .025;
        compare("small displacement reuse", *cpu, *gpu, p, x, box, 1);
        x[1] += box[1];
        compare("whole-box image reuse", *cpu, *gpu, p, x, box, 1);
        x[0] += .11;
        compare("skin threshold rebuild", *cpu, *gpu, p, x, box, 2);
        auto saved = x;
        double savedBox[3] = {box[0], box[1], box[2]};
        for (double& v : x) v *= .98;
        for (double& v : box) v *= .98;
        compare("NPT trial box", *cpu, *gpu, p, x, box, 3);
        x = saved;
        for (int k = 0; k < 3; k++) box[k] = savedBox[k];
        compare("NPT rejected move restoration", *cpu, *gpu, p, x, box, 4);
        box[0] = 1.25; box[1] = 1.7; box[2] = 2.5;
        for (int i = 0; i < p.n; i++) for (int k = 0; k < 3; k++) x[3*i+k] = uniform(random)*box[k];
        compare("one/two/three periodic cells", *cpu, *gpu, p, x, box, 5);
        for (double& v : x) v = uniform(random)*.15;
        compare("dense cell grows pair storage", *cpu, *gpu, p, x, box, 6);
        require(gpu->getNeighborListPairCount() == size_t(p.n)*(p.n-1), "dense list truncated");
        for (double& v : box) v = 50.;
        for (int i = 0; i < p.n; i++) for (int k = 0; k < 3; k++) x[3*i+k] = uniform(random)*box[k];
        compare("large empty box and storage cap", *cpu, *gpu, p, x, box, 7);
        cpu.reset(); gpu.reset();
        p.n = 2; p.q.resize(6);
        cpu.reset(createCpu(p)); gpu.reset(createCuda(p));
        for (double& v : box) v = 2.;
        x = {.1, .1, .1, .705, .1, .1};
        compare("pair just outside physical cutoff", *cpu, *gpu, p, x, box, 1);
        x[3] = .695;
        compare("cutoff crossing without rebuild", *cpu, *gpu, p, x, box, 1);
        x[3] = 1.05;
        compare("empty pair list", *cpu, *gpu, p, x, box, 2);
        require(gpu->getNeighborListPairCount() == 0, "expected empty neighbor list");
        x[3] = 1.6;
        compare("pair reenters through periodic boundary", *cpu, *gpu, p, x, box, 3);
        cpu.reset(); gpu.reset();
        p.n = 1; p.q.resize(3);
        cpu.reset(createCpu(p)); gpu.reset(createCuda(p)); x.resize(3);
        compare("single atom zero-allocation list", *cpu, *gpu, p, x, box, 1);
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
