// (patch) extern "C" entry points of the l1x / `_l1neg` patch. Included at file scope;
// the Rust declarations are in src/sfnn_l1x.rs.

// Accumulates the weight gradients of the extra L1 inputs.
extern "C" int bulletou_cuda_cpp_sfnn_l1x_backward_device(
    BulletOuCudaCppContext* ctx,
    const BulletOuCudaCppI32Buffer* bits,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* w_gradients,
    size_t batch,
    size_t l1_out,
    size_t stacks,
    size_t dims) {
    return sfnn_l1x_backward_device_impl(ctx, bits, buckets, l1_gradients, w_gradients, batch, l1_out, stacks, dims);
}

// Selects the L2 input width (2 or 3 branches per L1 unit) for the following SFNN calls.
extern "C" int bulletou_cuda_cpp_context_set_sfnn_l1_neg(BulletOuCudaCppContext* ctx, int enabled) {
    if (ctx == nullptr) return fail_message("null CUDA context");
    ctx->sfnn_l1_neg = enabled != 0;
    return 0;
}
