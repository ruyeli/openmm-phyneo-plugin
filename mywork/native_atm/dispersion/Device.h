#pragma once
#include "Engine.h"
#include <cuda.h>

namespace NativeDispersion {
class DeviceEngine {
public:
    virtual ~DeviceEngine() = default;
    virtual double evaluateMixed(const double* box, CUstream stream, const void* offsets,
                                 CUdeviceptr positions, CUdeviceptr corrections, CUdeviceptr order,
                                 int stride, CUdeviceptr force, bool energy) = 0;
};
DeviceEngine* createDevice(const Parameters& params);
}
