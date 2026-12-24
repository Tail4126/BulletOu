// (patch) Extra 0/1 inputs of the SFNN L1 layer (fc_0), "l1x". Included inside the
// backend's anonymous namespace; the extern "C" part is in sfnn_l1x_api.cuh.
//
// Adds w[stack][bit][o] of every set bit to the L1 output z[o], which equals `dims` extra 0/1
// inputs of fc_0 (dims <= 512). The meaning of each bit is defined by
// bulletou_lib::value::sfnn_l1x; this file only sees `dims` and the bits.
//
// Weight layout: [stack][bit][l1_out].
// Bit layout: sfnn_l1x_words(dims) ints per sample; bit i is bit (i % 32) of word (i / 32).

constexpr size_t SFNN_L1X_MAX_DIMS = 512;  // same as SFNN_L1X_MAX_DIMS in src/sfnn_l1x.rs

// Same as sfnn_l1x_words() in src/sfnn_l1x.rs.
__host__ __device__ inline size_t sfnn_l1x_words(size_t dims) { return (dims + 31) / 32; }

__device__ __forceinline__ int sfnn_l1x_quantize_i8(float w) {
    // Same as the exporter (sfnn_quantise_i8): ties round away from zero.
    const float q = roundf(w * 64.0f);
    return static_cast<int>(fminf(127.0f, fmaxf(-128.0f, q)));
}

// mode 0: FP32. mode 1: L1 QAT (weights on the 1/64 grid). mode 2: dense QAT (also updates the integer raw).
__global__ void sfnn_l1x_l1_add_kernel(const int* bits, const int* buckets, const float* w,
    float* l1, int* raw, size_t batch, size_t l1_out, size_t stacks, size_t dims, int mode) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * l1_out) return;
    const size_t sample = i / l1_out, o = i % l1_out;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= stacks) return;
    const float* ws = w + static_cast<size_t>(bucket) * dims * l1_out + o;
    const size_t words = sfnn_l1x_words(dims);
    const int* row = bits + words * sample;
    long long add_q = 0;
    float add = 0.0f;
    for (size_t word = 0; word < words; ++word) {
        unsigned int b = static_cast<unsigned int>(row[word]);
        while (b) {
            const size_t k = word * 32 + static_cast<size_t>(__ffs(static_cast<int>(b)) - 1);
            b &= b - 1u;
            if (mode == 2) add_q += 127LL * sfnn_l1x_quantize_i8(ws[k * l1_out]);
            else if (mode == 1) add += static_cast<float>(sfnn_l1x_quantize_i8(ws[k * l1_out])) / 64.0f;
            else add += ws[k * l1_out];
        }
    }
    if (mode == 2) {
        if (add_q == 0) return;
        const int v = static_cast<int>(static_cast<long long>(raw[i]) + add_q);
        raw[i] = v;
        l1[i] = static_cast<float>(static_cast<double>(v) / 8128.0);
    } else if (add != 0.0f) {
        l1[i] += add;
    }
}

// dL/dw[stack][bit][o] += dL/dz[sample][o] (only samples whose bit is set).
__global__ void sfnn_l1x_l1_backward_kernel(const int* bits, const int* buckets, const float* l1_grad,
    float* w_grad, size_t batch, size_t l1_out, size_t stacks, size_t dims) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * l1_out) return;
    const size_t sample = i / l1_out, o = i % l1_out;
    const float g = l1_grad[i];
    if (g == 0.0f) return;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= stacks) return;
    float* gs = w_grad + static_cast<size_t>(bucket) * dims * l1_out + o;
    const size_t words = sfnn_l1x_words(dims);
    const int* row = bits + words * sample;
    for (size_t word = 0; word < words; ++word) {
        unsigned int b = static_cast<unsigned int>(row[word]);
        while (b) {
            const size_t k = word * 32 + static_cast<size_t>(__ffs(static_cast<int>(b)) - 1);
            b &= b - 1u;
            atomicAdd(gs + k * l1_out, g);
        }
    }
}

#ifndef SFNN_L1X_KERNELS_ONLY  // defined by sfnn_l1x_kernels_test.cpp

// Called right after the L1 affine layer, before the activations. No-op without l1x.
static int sfnn_l1x_apply(BulletOuCudaCppContext* ctx, const int* buckets, float* l1,
    size_t batch, size_t l1_out, size_t stacks) {
    const SfnnL1xConfig& x = ctx->l1x;
    if (x.bits == nullptr) return 0;
    const int mode = ctx->dense_qat ? 2 : (x.fake_quant ? 1 : 0);
    if (mode == 2 && ctx->dense_qat_l1_raw == nullptr) return fail_message("l1x: dense QAT raw buffer missing");
    int blocks = 0;
    if (block_count_1d(batch * l1_out, 256, &blocks, "sfnn l1x L1") != 0) return -1;
    sfnn_l1x_l1_add_kernel<<<blocks, 256, 0, ctx->stream>>>(x.bits, buckets, x.w, l1,
        mode == 2 ? ctx->dense_qat_l1_raw : nullptr, batch, l1_out, stacks, x.dims, mode);
    return check_kernel_launch("sfnn l1x L1");
}

// Holds the l1x inputs of one forward call in the context, and clears them on return.
struct SfnnL1xScope {
    BulletOuCudaCppContext* ctx = nullptr;

    int bind(BulletOuCudaCppContext* target, const BulletOuCudaCppI32Buffer* bits, const BulletOuCudaCppF32Buffer* w,
        size_t dims, size_t batch, size_t l1_out, size_t stacks, bool fake_quant) {
        if ((bits == nullptr) != (w == nullptr)) return fail_message("sfnn l1x bits and weights must be passed together");
        if (bits == nullptr) return 0;
        if (!target) return fail_message("null CUDA context");
        if (dims == 0 || dims > SFNN_L1X_MAX_DIMS) return fail_message("sfnn l1x: dims must be 1..512");
        if (validate_i32_buffer(target, const_cast<BulletOuCudaCppI32Buffer*>(bits), sfnn_l1x_words(dims) * batch, "sfnn l1x bits") != 0 ||
            validate_buffer(target, const_cast<BulletOuCudaCppF32Buffer*>(w), stacks * dims * l1_out, "sfnn l1x weights") != 0) {
            return -1;
        }
        if (target->bn[1].params) return fail_message("sfnn l1x does not support L1 batch norm");
        ctx = target;
        ctx->l1x = SfnnL1xConfig{bits->ptr, w->ptr, dims, fake_quant};
        return 0;
    }

    ~SfnnL1xScope() { if (ctx) ctx->l1x = SfnnL1xConfig{}; }
};

int sfnn_l1x_backward_device_impl(
    BulletOuCudaCppContext* ctx,
    const BulletOuCudaCppI32Buffer* bits,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* w_gradients,
    size_t batch,
    size_t l1_out,
    size_t stacks,
    size_t dims) {
    if (!ctx) return fail_message("null CUDA context");
    if (dims == 0 || dims > SFNN_L1X_MAX_DIMS) return fail_message("sfnn l1x: dims must be 1..512");
    if (validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(bits), sfnn_l1x_words(dims) * batch, "sfnn l1x bits") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(buckets), batch, "sfnn l1x buckets") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1_gradients), batch * l1_out, "sfnn l1x l1 gradients") != 0 ||
        validate_buffer(ctx, w_gradients, stacks * dims * l1_out, "sfnn l1x weight gradients") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) return -1;
    int blocks = 0;
    if (block_count_1d(batch * l1_out, 256, &blocks, "sfnn l1x backward") != 0) return -1;
    sfnn_l1x_l1_backward_kernel<<<blocks, 256, 0, ctx->stream>>>(bits->ptr, buckets->ptr, l1_gradients->ptr,
        w_gradients->ptr, batch, l1_out, stacks, dims);
    return check_kernel_launch("sfnn l1x backward");
}

#endif  // SFNN_L1X_KERNELS_ONLY
