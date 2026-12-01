// Apple unified memory: DRAM read bandwidth of the GPU alone, the CPU alone, and both at once. arg: GPU threads in K
//   clang++ -std=c++17 -O3 -fobjc-arc tt/bwprobe.mm -framework Metal -framework Foundation -o bwprobe
// M5 (2026-12): GPU alone ~120 GB/s, CPU 10 threads ~130 GB/s, both ~155 GB/s
// DRAM read bandwidth: GPU alone, CPU alone, and both at once on separate buffers
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static const char * ksrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const uint4 * a [[buffer(0)]], device uint * out [[buffer(1)]], constant uint & n [[buffer(2)]],
               uint tid [[thread_position_in_grid]], uint nth [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint i = tid; i < n; i += nth) acc ^= a[i];
    out[tid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
)";

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// one CPU thread: sum its slice repeatedly until stop
static void cpu_reader(const uint8_t * p, size_t bytes, std::atomic<bool> * stop, std::atomic<uint64_t> * done_bytes, uint64_t * sink) {
    uint64x2_t acc = vdupq_n_u64(0);
    while (!stop->load(std::memory_order_relaxed)) {
        const uint64_t * q = (const uint64_t *) p;
        for (size_t i = 0; i < bytes / 8; i += 8) {
            acc = vaddq_u64(acc, vld1q_u64(q + i + 0));
            acc = vaddq_u64(acc, vld1q_u64(q + i + 2));
            acc = vaddq_u64(acc, vld1q_u64(q + i + 4));
            acc = vaddq_u64(acc, vld1q_u64(q + i + 6));
        }
        done_bytes->fetch_add(bytes, std::memory_order_relaxed);
    }
    *sink = vgetq_lane_u64(acc, 0) ^ vgetq_lane_u64(acc, 1);
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        const size_t BYTES = 1ull << 30; // 1 GiB per side, far beyond any cache
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ksrc] options:nil error:&err];
        if (!lib) { printf("compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLBuffer> ga = [dev newBufferWithLength:BYTES options:MTLResourceStorageModeShared];
        memset(ga.contents, 1, BYTES);
        const uint NTH = argc > 1 ? (uint) atoi(argv[1]) * 1024 : 256 * 1024;
        id<MTLBuffer> out = [dev newBufferWithLength:NTH * 4 options:MTLResourceStorageModeShared];
        const uint n4 = (uint) (BYTES / 16);

        std::vector<uint8_t> cbuf(BYTES);
        memset(cbuf.data(), 1, BYTES);

        auto gpu_run = [&](int reps, double * gbps) {
            double tsum = 0;
            for (int r = 0; r < reps; r++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:ps];
                [ce setBuffer:ga offset:0 atIndex:0];
                [ce setBuffer:out offset:0 atIndex:1];
                [ce setBytes:&n4 length:4 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(NTH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (r > 0) tsum += cb.GPUEndTime - cb.GPUStartTime; // skip warm-up
            }
            *gbps = (double) BYTES * (reps - 1) / tsum / 1e9;
        };

        auto cpu_start = [&](int nthreads, std::atomic<bool> & stop, std::atomic<uint64_t> & done, std::vector<std::thread> & th, std::vector<uint64_t> & sinks) {
            sinks.assign(nthreads, 0);
            const size_t slice = BYTES / nthreads / 64 * 64;
            for (int t = 0; t < nthreads; t++) th.emplace_back(cpu_reader, cbuf.data() + t * slice, slice, &stop, &done, &sinks[t]);
        };

        double g;
        gpu_run(4, &g);
        gpu_run(11, &g);
        printf("GPU alone                 : %6.1f GB/s\n", g);

        for (int nt : {4, 10}) {
            std::atomic<bool> stop{false};
            std::atomic<uint64_t> done{0};
            std::vector<std::thread> th; std::vector<uint64_t> sinks;
            cpu_start(nt, stop, done, th, sinks);
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const uint64_t b0 = done.load(); const double t0 = now();
            std::this_thread::sleep_for(std::chrono::milliseconds(2000));
            const uint64_t b1 = done.load(); const double t1 = now();
            stop = true; for (auto & x : th) x.join();
            printf("CPU alone, %2d threads     : %6.1f GB/s\n", nt, (b1 - b0) / (t1 - t0) / 1e9);
        }

        for (int nt : {4, 10}) {
            std::atomic<bool> stop{false};
            std::atomic<uint64_t> done{0};
            std::vector<std::thread> th; std::vector<uint64_t> sinks;
            cpu_start(nt, stop, done, th, sinks);
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const uint64_t b0 = done.load(); const double t0 = now();
            gpu_run(11, &g);
            const uint64_t b1 = done.load(); const double t1 = now();
            stop = true; for (auto & x : th) x.join();
            const double c = (b1 - b0) / (t1 - t0) / 1e9;
            printf("GPU + CPU(%2d threads)     : GPU %6.1f + CPU %6.1f = %6.1f GB/s\n", nt, g, c, g + c);
        }
    }
    return 0;
}
