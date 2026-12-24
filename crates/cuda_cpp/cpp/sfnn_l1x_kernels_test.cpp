// (patch) Runs the kernels of sfnn_l1x.cuh on the CPU and compares them with a plain reference.
// Needs neither CUDA nor a GPU; not part of the cargo build:
//   clang++ -std=c++17 -O1 -fsanitize=address,undefined sfnn_l1x_kernels_test.cpp -o l1x_test && ./l1x_test
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#define __global__ static
#define __host__
#define __device__
#define __forceinline__ inline
struct Dim { unsigned int x; };
static Dim blockIdx, blockDim, threadIdx;
static int __ffs(int v) { return __builtin_ffs(v); }
static float atomicAdd(float* p, float v) { const float old = *p; *p += v; return old; }

#define SFNN_L1X_KERNELS_ONLY
#include "sfnn_l1x.cuh"

// Runs one kernel for every thread of `blocks` blocks of 256 threads.
template <class F> static void launch(size_t count, F kernel) {
    blockDim.x = 256;
    for (blockIdx.x = 0; blockIdx.x < (count + 255) / 256; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) kernel();
}

static int failures = 0;
template <class T> static void expect_same(const char* what, size_t dims, const std::vector<T>& a, const std::vector<T>& b) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::printf("FAILED %s dims=%zu at %zu: %g != %g\n", what, dims, i, double(a[i]), double(b[i]));
            ++failures;
            return;
        }
    }
}

int main() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-2.2f, 2.2f);
    const size_t batch = 131, l1_out = 8, stacks = 3;
    for (size_t dims : {1, 7, 31, 32, 33, 56, 63, 64, 65, 139, 307, 511, 512}) {
        const size_t words = (dims + 31) / 32;
        std::vector<std::vector<bool>> on(batch, std::vector<bool>(dims));
        std::vector<int> bits(batch * words), buckets(batch);
        std::vector<float> w(stacks * dims * l1_out), z(batch * l1_out), grad(batch * l1_out);
        std::vector<int> raw(batch * l1_out);
        for (size_t s = 0; s < batch; ++s) {
            buckets[s] = s % 10 == 9 ? -1 : int(rng() % stacks);  // -1: skipped position
            for (size_t k = 0; k < dims; ++k) {
                on[s][k] = rng() % 3 == 0;
                if (on[s][k]) bits[s * words + k / 32] |= int(1u << (k % 32));
            }
        }
        for (float& v : w) v = uniform(rng);
        for (float& v : z) v = uniform(rng);
        for (float& v : grad) v = rng() % 5 == 0 ? 0.0f : uniform(rng);
        for (int& v : raw) v = int(rng() % 20000) - 10000;

        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> got = z, want = z;
            std::vector<int> got_raw = raw, want_raw = raw;
            launch(batch * l1_out, [&] {
                sfnn_l1x_l1_add_kernel(bits.data(), buckets.data(), w.data(), got.data(), mode == 2 ? got_raw.data() : nullptr,
                    batch, l1_out, stacks, dims, mode);
            });
            for (size_t s = 0; s < batch; ++s) {
                if (buckets[s] < 0) continue;
                for (size_t o = 0; o < l1_out; ++o) {
                    float add = 0.0f;
                    long long add_q = 0;
                    for (size_t k = 0; k < dims; ++k) {
                        if (!on[s][k]) continue;
                        const float v = w[(size_t(buckets[s]) * dims + k) * l1_out + o];
                        const float q = std::fmin(127.0f, std::fmax(-128.0f, std::round(v * 64.0f)));
                        add += mode == 0 ? v : q / 64.0f;
                        add_q += 127LL * (long long)q;
                    }
                    const size_t i = s * l1_out + o;
                    if (mode < 2) {
                        if (add != 0.0f) want[i] += add;
                    } else if (add_q != 0) {
                        want_raw[i] += int(add_q);
                        want[i] = float(double(want_raw[i]) / 8128.0);
                    }
                }
            }
            expect_same("L1 output", dims, got, want);
            expect_same("L1 raw", dims, got_raw, want_raw);
        }

        std::vector<float> got(w.size(), 0.5f), want(w.size(), 0.5f);
        launch(batch * l1_out, [&] {
            sfnn_l1x_l1_backward_kernel(bits.data(), buckets.data(), grad.data(), got.data(), batch, l1_out, stacks, dims);
        });
        for (size_t s = 0; s < batch; ++s)
            for (size_t o = 0; o < l1_out; ++o)
                for (size_t k = 0; k < dims; ++k)
                    if (buckets[s] >= 0 && on[s][k])
                        want[(size_t(buckets[s]) * dims + k) * l1_out + o] += grad[s * l1_out + o];
        expect_same("weight gradient", dims, got, want);
    }
    std::puts(failures == 0 ? "ok" : "FAILED");
    return failures != 0;
}
