// Optional CUDA 13 CUPTI helper. Enable only after the wall-clock benchmark.
// Return aggregate device times, including the share due to the ATM kernels.
#include <cupti.h>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

namespace {
struct Timing {
    unsigned long long calls = 0, ns = 0;
    unsigned int regs = 0, shared = 0;
};
std::map<std::string, Timing> kernels;
size_t dropped = 0;
std::mutex guard;

void CUPTIAPI allocate(uint8_t** data, size_t* bytes, size_t* limit) {
    *bytes = 8*1024*1024;
    *data = static_cast<uint8_t*>(std::malloc(*bytes));
    *limit = 0;
}

void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t* data, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* activity = nullptr;
    while (cuptiActivityGetNextRecord(data, valid, &activity) == CUPTI_SUCCESS) {
        if (activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
            continue;
        auto& kernel = *reinterpret_cast<CUpti_ActivityKernel10*>(activity);
        auto& row = kernels[kernel.name ? kernel.name : "(unknown)"];
        row.calls++;
        row.ns += kernel.end-kernel.start;
        row.regs = kernel.registersPerThread;
        row.shared = kernel.staticSharedMemory + kernel.dynamicSharedMemory;
    }
    size_t lost = 0;
    cuptiActivityGetNumDroppedRecords(ctx, stream, &lost);
    dropped += lost;
    std::free(data);
}
}

extern "C" int startTrace() {
    auto err = cuptiActivityRegisterCallbacks(allocate, collect);
    if (err != CUPTI_SUCCESS)
        return err;
    return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}

extern "C" int stopTrace(const char* output) {
    auto err = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (err != CUPTI_SUCCESS)
        return err;
    err = cuptiActivityFlushAll(0);
    if (err != CUPTI_SUCCESS)
        return err;
    std::lock_guard<std::mutex> lock(guard);
    std::ofstream out(output);
    out << "calls\tns\tregisters\tshared\tkernel\n";
    for (auto& item : kernels) {
        auto& t = item.second;
        out << t.calls << '\t' << t.ns << '\t' << t.regs << '\t' << t.shared << '\t' << item.first << '\n';
    }
    return dropped || !out || kernels.empty() ? -1 : 0;
}
