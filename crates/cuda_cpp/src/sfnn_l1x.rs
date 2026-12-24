//! (パッチ) SFNN の fc_0 (L1) に足す 0/1 の入力 (l1x) と、`_l1neg` の印。
//!
//! 入力の定義と spec は `bulletou_lib::value::sfnn_l1x` にある。この crate は、入力の数 (`dims`) と
//! 局面ごとの bit の列だけを扱い、spec の中身は見ない。
//!
//! - 重みと勾配と optimizer の状態は、どれも `[stack][bit][l1_out]` の並び。
//! - bit の列は、1 局面あたり i32 `sfnn_l1x_words(dims)` 個 (bit i は word i / 32 の bit i % 32)。
//! - CUDA 側は `cpp/sfnn_l1x.cuh` (カーネル) と `cpp/sfnn_l1x_api.cuh` (extern "C")。

use std::cell::OnceCell;

use super::*;

/// 入力の数の上限。CUDA 側の `SFNN_L1X_MAX_DIMS` と同じにすること。
pub const SFNN_L1X_MAX_DIMS: usize = 512;

/// 1 局面あたりの bit の列の長さ (i32 の数)。
pub const fn sfnn_l1x_words(dims: usize) -> usize {
    dims.div_ceil(32)
}

/// パッチが `SfnnForwardShape` に足す情報。`Default` は本家と同じ (何も足さない)。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SfnnL1Ext {
    /// `_l1neg`: L2 の入力に、L1 の出力の負の側の CReLU も足す
    /// (`[square | linear]` の 2 × H1 が `[square | linear | negative linear]` の 3 × H1 になる)。
    pub l1_neg: bool,
    /// l1x の spec (0 = なし)。0 でないのに l1x の重みがない推論と書き出しはエラーになる。
    pub l1x_spec: u32,
}

impl SfnnL1Ext {
    /// l1x はなく、`_l1neg` だけを指定する。
    pub const fn neg(l1_neg: bool) -> Self {
        Self { l1_neg, l1x_spec: 0 }
    }
}

impl SfnnForwardShape {
    /// L1 の 1 unit あたりの L2 の入力の数 (square と linear。`_l1neg` なら negative linear も)。
    pub fn l2_branches(self) -> usize {
        if self.l1_ext.l1_neg { 3 } else { 2 }
    }
}

/// l1x の重みを nn.bin と同じ int8 (64 倍、0.5 は 0 から遠い方に丸める) にして戻す。
pub fn sfnn_l1x_quantize_dequant(w: f32) -> f32 {
    ((f64::from(w) * 64.0).round().clamp(-128.0, 127.0) / 64.0) as f32
}

/// l1x の重みの長さ。
pub fn sfnn_l1x_weights_len(shape: SfnnForwardShape, dims: usize) -> usize {
    shape.num_stacks * dims * shape.l1_out()
}

/// l1x の重みの長さから入力の数を求める (1..=512 で、割り切れなければエラー)。
pub fn sfnn_l1x_dims_from_len(shape: SfnnForwardShape, len: usize) -> Result<usize> {
    let per_bit = shape.num_stacks * shape.l1_out();
    if per_bit == 0 || len % per_bit != 0 {
        return Err(CudaCppError::message(format!("SFNN l1x weights length {len} is not a multiple of stacks * l1_out ({per_bit})")));
    }
    let dims = len / per_bit;
    validate_dims(dims)?;
    Ok(dims)
}

fn validate_dims(dims: usize) -> Result<()> {
    if dims == 0 || dims > SFNN_L1X_MAX_DIMS {
        return Err(CudaCppError::message(format!("SFNN l1x inputs must be 1..={SFNN_L1X_MAX_DIMS}, got {dims}")));
    }
    Ok(())
}

/// l1x の学習状態 (重みは `SfnnForwardDeviceWeights::l1xw`)。
#[derive(Debug)]
pub struct SfnnL1xTrainState {
    /// 入力の数。
    pub dims: usize,
    pub gradients: F32Buffer,
    pub optimizer: RangerParamState,
    /// 次の step で使う bit (`stage_l1x_bits`)。step で使うと空になる。
    pub(crate) pending_bits: Option<Vec<i32>>,
}

/// l1x の重みと optimizer の状態の読み出し (checkpoint 用)。
#[derive(Debug, Clone, PartialEq)]
pub struct SfnnL1xReadback {
    /// 学習に使った spec。
    pub spec: u32,
    /// 入力の数。
    pub dims: usize,
    /// LayerStack の数。
    pub stacks: usize,
    pub weights: Vec<f32>,
    pub momentum: Vec<f32>,
    pub velocity: Vec<f32>,
    pub slow_params: Vec<f32>,
}

/// 推論の FFI に渡す l1x の引数 (bit、重み、入力の数)。l1x がなければ null と 0。
pub(crate) fn forward_args(
    weights: &SfnnForwardDeviceWeights,
    batch: &SfnnForwardDeviceBatch,
) -> Result<(*mut ffi::BulletOuCudaCppI32Buffer, *mut ffi::BulletOuCudaCppF32Buffer, usize)> {
    let shape = weights.shape;
    match (weights.l1xw.get(), batch.l1x_bits.get()) {
        (Some(w), Some(bits)) => {
            let dims = sfnn_l1x_dims_from_len(shape, w.len())?;
            expect_len("device sfnn l1x bits", sfnn_l1x_words(dims) * batch.batch_size, bits.len())?;
            Ok((bits.as_ptr(), w.as_ptr(), dims))
        }
        (Some(_), None) => Err(CudaCppError::message("SFNN l1x weights are present but the batch has no l1x bits")),
        (None, _) if shape.l1_ext.l1x_spec != 0 => {
            Err(CudaCppError::message("this SFNN architecture has l1x inputs, but the l1x weights are not loaded"))
        }
        (None, _) => Ok((std::ptr::null_mut(), std::ptr::null_mut(), 0)),
    }
}

/// `OnceCell` に入った buffer を複製する。
pub(crate) fn try_clone_cell(ctx: &Context, src: &OnceCell<F32Buffer>) -> Result<OnceCell<F32Buffer>> {
    src.get().map(|b| b.try_clone_device(ctx)).transpose().map(|b| b.map_or_else(OnceCell::new, OnceCell::from))
}

/// `src` の l1x の重みを `dst` に写す (どちらかだけにあればエラー)。
pub(crate) fn copy_cell(ctx: &Context, dst: &OnceCell<F32Buffer>, src: &OnceCell<F32Buffer>) -> Result<()> {
    match (dst.get(), src.get()) {
        (Some(dst), Some(src)) => dst.copy_from(ctx, src),
        (None, None) => Ok(()),
        _ => Err(CudaCppError::message("sfnn l1x weights: present in only one of the two weight sets")),
    }
}

impl SfnnForwardDeviceBatch {
    /// fc_0 に足す入力の bit を設定する。`None` なら何もしない (l1x がないとき)。
    pub fn set_l1x_bits(&self, ctx: &Context, bits: Option<&[i32]>) -> Result<()> {
        let Some(bits) = bits else { return Ok(()) };
        if self.l1x_bits.get().is_none() {
            let _ = self.l1x_bits.set(I32Buffer::new(ctx, bits.len())?);
        }
        let buffer = self.l1x_bits.get().expect("allocated above");
        expect_len("device sfnn l1x bits", buffer.len(), bits.len())?;
        buffer.upload(ctx, bits)
    }
}

/// 転送用の slot が持つ、l1x の bit の置き場。
#[derive(Debug, Default)]
pub(crate) struct UploadSlot {
    /// 次の `upload` で送る bit。
    pub(crate) bits: Option<Vec<i32>>,
    /// 最初に使うときに確保する。
    pinned: Option<I32PinnedBuffer>,
}

impl SfnnTrainStepUploadSlot {
    /// l1x の bit を、ほかの入力と同じくピン留めしたメモリー経由で `upload_ctx` のストリームに載せる。
    /// `upload` の中 (前の転送の完了を待った後、`upload_ready` を記録する前) で呼ぶこと。
    pub(crate) fn upload_l1x_bits(&mut self, upload_ctx: &Context) -> Result<()> {
        let Some(bits) = self.l1x.bits.take() else { return Ok(()) };
        if self.l1x.pinned.is_none() {
            self.l1x.pinned = Some(I32PinnedBuffer::new(upload_ctx, bits.len())?);
        }
        if self.device_batch.l1x_bits.get().is_none() {
            let _ = self.device_batch.l1x_bits.set(I32Buffer::new(upload_ctx, bits.len())?);
        }
        let (Some(pinned), Some(device)) = (&self.l1x.pinned, self.device_batch.l1x_bits.get()) else {
            unreachable!("allocated above")
        };
        expect_len("device sfnn l1x bits", device.len(), bits.len())?;
        // ピン留めしたメモリーに写してから戻るので、`bits` はここで捨ててよい。
        pinned.upload_to_device(upload_ctx, device, &bits)
    }
}

impl SfnnTrainStepRunner {
    /// fc_0 に足す入力 (`dims` 個) を有効にする。`state` がなければ重みも optimizer の状態も 0 から始める。
    pub fn enable_l1x(&mut self, ctx: &Context, dims: usize, state: Option<&SfnnL1xReadback>) -> Result<()> {
        validate_dims(dims)?;
        if self.shape.l1_ext.l1x_spec == 0 {
            return Err(CudaCppError::message("SFNN l1x is not part of this architecture"));
        }
        if self.batch_norm.is_some() {
            return Err(CudaCppError::message("SFNN l1x does not support batch norm"));
        }
        if self.shape.has_compact_l1() || self.shape.has_grouped_l1() {
            return Err(CudaCppError::message("SFNN l1x does not support common+shard / grouped L1"));
        }
        let len = sfnn_l1x_weights_len(self.shape, dims);
        let zeros = vec![0.0f32; len];
        let (w, m, v, slow) = match state {
            Some(st) => {
                if st.dims != dims {
                    return Err(CudaCppError::message(format!("SFNN l1x state has {} inputs, expected {dims}", st.dims)));
                }
                expect_len("l1x weights", len, st.weights.len())?;
                expect_len("l1x momentum", len, st.momentum.len())?;
                expect_len("l1x velocity", len, st.velocity.len())?;
                expect_len("l1x slow_params", len, st.slow_params.len())?;
                (st.weights.as_slice(), st.momentum.as_slice(), st.velocity.as_slice(), st.slow_params.as_slice())
            }
            None => (zeros.as_slice(), zeros.as_slice(), zeros.as_slice(), zeros.as_slice()),
        };
        self.weights.l1xw = OnceCell::from(F32Buffer::from_host(ctx, w)?);
        let gradients = F32Buffer::new(ctx, len)?;
        gradients.fill(ctx, 0.0)?;
        let optimizer = RangerParamState::from_host_state(ctx, len, RangerParamHostState {
            momentum: m,
            velocity: v,
            slow_params: slow,
        })?;
        self.l1x = Some(SfnnL1xTrainState { dims, gradients, optimizer, pending_bits: None });
        Ok(())
    }

    /// 次の step の batch の、fc_0 に足す入力の bit を渡す (l1x が有効なときは step ごとに必ず呼ぶ)。
    /// l1x が有効でなければ `None` を渡す。
    pub fn stage_l1x_bits(&mut self, bits: Option<Vec<i32>>) -> Result<()> {
        match (self.l1x.as_mut(), bits) {
            (Some(l1x), Some(bits)) => {
                expect_len("sfnn staged l1x bits", sfnn_l1x_words(l1x.dims) * self.batch_size, bits.len())?;
                l1x.pending_bits = Some(bits);
                Ok(())
            }
            (None, None) => Ok(()),
            (Some(_), None) => Err(CudaCppError::message("SFNN l1x training batch has no l1x bits")),
            (None, Some(_)) => Err(CudaCppError::message("SFNN l1x is not enabled")),
        }
    }

    /// `stage_l1x_bits` で渡した bit を取り出す (l1x が有効でなければ `None`)。
    pub(crate) fn take_staged_l1x_bits(&mut self) -> Result<Option<Vec<i32>>> {
        let Some(l1x) = self.l1x.as_mut() else { return Ok(None) };
        match l1x.pending_bits.take() {
            Some(bits) => Ok(Some(bits)),
            None => Err(CudaCppError::message("SFNN l1x bits were not staged for this step")),
        }
    }

    /// 渡された bit を `self.device_batch` に載せる (パイプラインを使わない step 用)。
    pub(crate) fn upload_staged_l1x_bits(&mut self, ctx: &Context) -> Result<()> {
        let bits = self.take_staged_l1x_bits()?;
        self.device_batch.set_l1x_bits(ctx, bits.as_deref())
    }

    /// L1 の出力の勾配から、l1x の重みの勾配を足し込む。
    pub(crate) fn accumulate_l1x_gradients(&self, ctx: &Context, batch: &SfnnForwardDeviceBatch) -> Result<()> {
        let Some(l1x) = &self.l1x else { return Ok(()) };
        let bits = batch.l1x_bits.get()
            .ok_or_else(|| CudaCppError::message("SFNN l1x bits are missing in the train batch"))?;
        // SAFETY: all buffers are length-validated by the backend.
        check(unsafe {
            bulletou_cuda_cpp_sfnn_l1x_backward_device(
                ctx.as_ptr(),
                bits.as_ptr(),
                batch.buckets.as_ptr(),
                self.backward_workspace.l1_gradients.as_ptr(),
                l1x.gradients.as_ptr(),
                batch.batch_size,
                self.shape.l1_out(),
                self.shape.num_stacks,
                l1x.dims,
            )
        })
    }

    pub(crate) fn update_l1x_weights(&self, ctx: &Context, params: RangerUpdateParams, lr_multipliers: SfnnLayerLrMultipliers) -> Result<()> {
        let (Some(l1x), Some(l1xw)) = (&self.l1x, self.weights.l1xw.get()) else { return Ok(()) };
        let mut p = lr_multipliers.clip_params(params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight);
        // nn.bin では int8 (64 倍) にするので、その範囲に収める。
        p.radam.min_weight = -127.0 / 64.0;
        p.radam.max_weight = 127.0 / 64.0;
        // weight decay は L1 の重みと同じ (dense_weight_decay)。--sfnn-l1x-weight-decay false のときはかけない。
        if !lr_multipliers.l1x_weight_decay {
            p.radam.decay = 0.0;
        }
        let lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight);
        update_param_group_with_lr_multiplier(ctx, p, &l1x.gradients, l1xw, &l1x.optimizer, lr)
    }

    /// 学習率が変わったとき、SGD の momentum を L1 の重みと同じ比で直す。
    /// 返した buffer は、カーネルが終わるまで残しておくこと。
    pub(crate) fn rebase_l1x_sgd_momentum(&self, ctx: &Context, l1_weight_ratio: f32) -> Result<Option<F32Buffer>> {
        let Some(l1x) = self.l1x.as_ref().filter(|_| l1_weight_ratio != 1.0) else { return Ok(None) };
        let scale = F32Buffer::from_host(ctx, &[l1_weight_ratio])?;
        let momentum = &l1x.optimizer.momentum;
        scale_axis_rows_f32_device(ctx, momentum, &scale, 1, momentum.len())?;
        Ok(Some(scale))
    }

    /// 作り直した L1 の unit (`bucket * l1_hidden + unit`) の l1x の重みを 0 にし、
    /// その optimizer の状態も消す (l1x が有効でなければ何もしない)。
    pub fn reset_l1x_l1_units(&self, ctx: &Context, ids: &[usize]) -> Result<()> {
        let (Some(l1x), Some(l1xw)) = (&self.l1x, self.weights.l1xw.get()) else { return Ok(()) };
        if ids.is_empty() {
            return Ok(());
        }
        for buffer in [l1xw, &l1x.optimizer.momentum, &l1x.optimizer.velocity, &l1x.optimizer.slow_params] {
            let mut values = buffer.download(ctx)?;
            zero_l1x_units(&mut values, self.shape, l1x.dims, ids)?;
            buffer.upload(ctx, &values)?;
        }
        l1x.gradients.fill(ctx, 0.0)
    }

    /// l1x の重みと optimizer の状態を読み出す (checkpoint 用)。
    pub fn read_l1x(&self, ctx: &Context) -> Result<Option<SfnnL1xReadback>> {
        let (Some(l1x), Some(l1xw)) = (&self.l1x, self.weights.l1xw.get()) else { return Ok(None) };
        let st = l1x.optimizer.download(ctx)?;
        Ok(Some(SfnnL1xReadback {
            spec: self.shape.l1_ext.l1x_spec,
            dims: l1x.dims,
            stacks: self.shape.num_stacks,
            weights: l1xw.download(ctx)?,
            momentum: st.momentum,
            velocity: st.velocity,
            slow_params: st.slow_params,
        }))
    }

    /// l1x の重みを、nn.bin と同じ int8 (64 倍) の格子に丸めて proxy に入れる。
    pub(crate) fn copy_l1x_to_quantized_proxy(&self, ctx: &Context, proxy: &SfnnForwardDeviceWeights) -> Result<()> {
        let Some(w) = self.weights.l1xw.get() else { return Ok(()) };
        let q: Vec<f32> = w.download(ctx)?.iter().map(|&x| sfnn_l1x_quantize_dequant(x)).collect();
        if proxy.l1xw.get().is_none() {
            let _ = proxy.l1xw.set(F32Buffer::new(ctx, q.len())?);
        }
        let dst = proxy.l1xw.get().expect("allocated above");
        expect_len("sfnn l1x proxy weights", dst.len(), q.len())?;
        dst.upload(ctx, &q)
    }

    /// snapshot に入れる l1x の optimizer の状態。
    pub(crate) fn snapshot_l1x_optimizer(&self, ctx: &Context) -> Result<Option<RangerParamState>> {
        self.l1x.as_ref().map(|l1x| l1x.optimizer.try_clone_device(ctx)).transpose()
    }

    /// snapshot から l1x の optimizer の状態を戻す (重みは `SfnnForwardDeviceWeights` の側で戻す)。
    pub(crate) fn restore_l1x_optimizer(&mut self, ctx: &Context, src: Option<&RangerParamState>) -> Result<()> {
        match (&mut self.l1x, src) {
            (Some(l1x), Some(optimizer)) => {
                l1x.optimizer.copy_from_device(ctx, optimizer)?;
                l1x.gradients.fill(ctx, 0.0)?;
                l1x.pending_bits = None;
                Ok(())
            }
            (None, None) => Ok(()),
            _ => Err(CudaCppError::message("SFNN l1x snapshot mismatch")),
        }
    }
}

/// `values` (`[stack][bit][l1_out]`) の、L1 の unit `ids` (`bucket * l1_hidden + unit`) の部分を 0 にする。
fn zero_l1x_units(values: &mut [f32], shape: SfnnForwardShape, dims: usize, ids: &[usize]) -> Result<()> {
    let l1_out = shape.l1_out();
    for &id in ids {
        let (stack, unit) = (id / shape.l1_hidden, id % shape.l1_hidden);
        if stack >= shape.num_stacks {
            return Err(CudaCppError::message("SFNN l1x L1 reset: unit id out of range"));
        }
        for bit in 0..dims {
            values[(stack * dims + bit) * l1_out + unit] = 0.0;
        }
    }
    Ok(())
}

unsafe extern "C" {
    fn bulletou_cuda_cpp_context_set_sfnn_l1_neg(ctx: *mut ffi::BulletOuCudaCppContext, enabled: i32) -> i32;
    fn bulletou_cuda_cpp_sfnn_l1x_backward_device(
        ctx: *mut ffi::BulletOuCudaCppContext,
        bits: *mut ffi::BulletOuCudaCppI32Buffer,
        buckets: *mut ffi::BulletOuCudaCppI32Buffer,
        l1_gradients: *mut ffi::BulletOuCudaCppF32Buffer,
        w_gradients: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize,
        l1_out: usize,
        stacks: usize,
        dims: usize,
    ) -> i32;
}

impl Context {
    /// `_l1neg` かどうかを CUDA 側に伝える。SFNN の関数を呼ぶ前に、毎回 shape から設定する
    /// (CUDA 側は、これで L2 の入力の数を決めて buffer の長さを調べる)。
    pub(crate) fn set_sfnn_l1_neg(&self, enabled: bool) -> Result<()> {
        // SAFETY: the context is valid; the backend only stores the flag.
        check(unsafe { bulletou_cuda_cpp_context_set_sfnn_l1_neg(self.as_ptr(), i32::from(enabled)) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_cover_every_bit() {
        // 139 = _l1decl + _l1kingpos + _l1hand + _l1progress8
        for (dims, words) in [(1, 1), (32, 1), (33, 2), (56, 2), (139, 5), (307, 10), (SFNN_L1X_MAX_DIMS, 16)] {
            assert_eq!(sfnn_l1x_words(dims), words, "{dims}");
        }
    }

    #[test]
    fn dims_and_branches_follow_the_shape() {
        let mut shape = crate::tests::tiny_sfnn_shape();
        assert_eq!(shape.l1_ext, SfnnL1Ext::default());
        assert_eq!(shape.l2_in(), 2 * shape.l1_hidden);
        shape.l1_ext = SfnnL1Ext::neg(true);
        assert_eq!(shape.l2_in(), 3 * shape.l1_hidden);
        let per_bit = shape.num_stacks * shape.l1_out();
        assert_eq!(sfnn_l1x_dims_from_len(shape, 139 * per_bit).unwrap(), 139);
        for len in [0, 139 * per_bit + 1, (SFNN_L1X_MAX_DIMS + 1) * per_bit] {
            assert!(sfnn_l1x_dims_from_len(shape, len).is_err(), "{len}");
        }
    }

    #[test]
    fn zeroing_units_leaves_the_others() {
        let mut shape = crate::tests::tiny_sfnn_shape();
        shape.num_stacks = 3;
        let (dims, l1_out, h) = (5, shape.l1_out(), shape.l1_hidden);
        let mut values = vec![1.0; sfnn_l1x_weights_len(shape, dims)];
        zero_l1x_units(&mut values, shape, dims, &[h + 1]).unwrap();
        for (i, &v) in values.iter().enumerate() {
            let (stack, unit) = (i / (dims * l1_out), i % l1_out);
            assert_eq!(v, if stack == 1 && unit == 1 { 0.0 } else { 1.0 }, "{i}");
        }
        assert!(zero_l1x_units(&mut values, shape, dims, &[3 * h]).is_err());
    }

    /// 有効化・bit の転送・unit の作り直し・proxy・読み出しを、順に通す。
    #[test]
    #[ignore = "requires CUDA; l1x buffers and upload paths"]
    fn device_buffers_follow_the_host_values() {
        let (ctx, upload_ctx) = (Context::new(0).unwrap(), Context::new(0).unwrap());
        let mut host = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        host.shape.l1_ext.l1x_spec = 1;
        let shape = host.shape;
        let (dims, batch) = (40, 4);
        let mut runner = SfnnTrainStepRunner::new(&ctx, host, batch, 1).unwrap();
        // l1x のアーキテクチャなのに重みがない推論はエラー
        assert!(forward_args(&runner.weights, &runner.device_batch).is_err());
        assert!(runner.stage_l1x_bits(None).is_ok());
        assert!(runner.stage_l1x_bits(Some(vec![0; 2 * batch])).is_err());

        let len = sfnn_l1x_weights_len(shape, dims);
        let values = |k: usize| (0..len).map(|i| (i + k * len) as f32 / 1000.0).collect::<Vec<f32>>();
        let state = SfnnL1xReadback {
            spec: 1, dims, stacks: shape.num_stacks,
            weights: values(0), momentum: values(1), velocity: values(2), slow_params: values(3),
        };
        runner.enable_l1x(&ctx, dims, Some(&state)).unwrap();
        assert_eq!(runner.read_l1x(&ctx).unwrap().unwrap(), state);
        assert!(forward_args(&runner.weights, &runner.device_batch).is_err(), "no bits yet");
        assert!(runner.stage_l1x_bits(None).is_err());
        assert!(runner.stage_l1x_bits(Some(vec![0; batch])).is_err(), "40 inputs need 2 words");
        assert!(runner.take_staged_l1x_bits().is_err());

        // パイプラインの slot (2 つを交互に使い、2 回目は同じ buffer に上書きする)
        for step in 0..5 {
            let bits: Vec<i32> = (0..2 * batch).map(|i| (step * 100 + i) as i32).collect();
            runner.stage_l1x_bits(Some(bits.clone())).unwrap();
            let staged = runner.take_staged_l1x_bits().unwrap();
            let slot = &mut runner.upload_slots[step % 2];
            slot.l1x.bits = staged;
            let one = vec![1.0; batch];
            slot.upload(&upload_ctx, SfnnTrainStepHostBatch {
                stm_indices: &[0; 4], nstm_indices: &[0; 4], buckets: &[0, 1, 0, 1], targets: &one, entry_weights: &one,
                batch_size: batch, max_active: 1,
            }).unwrap();
            upload_ctx.synchronize().unwrap();
            assert_eq!(slot.device_batch.l1x_bits.get().unwrap().download(&ctx).unwrap(), bits);
            assert_eq!(forward_args(&runner.weights, &runner.upload_slots[step % 2].device_batch).unwrap().2, dims);
        }
        // パイプラインを使わない step
        let bits: Vec<i32> = (0..2 * batch as i32).collect();
        runner.stage_l1x_bits(Some(bits.clone())).unwrap();
        runner.upload_staged_l1x_bits(&ctx).unwrap();
        assert_eq!(runner.device_batch.l1x_bits.get().unwrap().download(&ctx).unwrap(), bits);

        // 量子化した proxy は、nn.bin と同じ格子に丸めた重み (2 回目は上書き)
        let proxy = SfnnForwardDeviceWeights::from_host(&ctx, host).unwrap();
        for _ in 0..2 {
            runner.copy_l1x_to_quantized_proxy(&ctx, &proxy).unwrap();
            let want: Vec<f32> = state.weights.iter().map(|&w| (w * 64.0).round() / 64.0).collect();
            assert_eq!(proxy.l1xw.get().unwrap().download(&ctx).unwrap(), want);
        }
        let copy = try_clone_cell(&ctx, &runner.weights.l1xw).unwrap();
        assert_eq!(copy.get().unwrap().download(&ctx).unwrap(), state.weights);

        // 作り直した unit だけ、重みと optimizer の状態が 0 になる
        runner.reset_l1x_l1_units(&ctx, &[shape.l1_hidden]).unwrap();
        let mut want = state.clone();
        for values in [&mut want.weights, &mut want.momentum, &mut want.velocity, &mut want.slow_params] {
            zero_l1x_units(values, shape, dims, &[shape.l1_hidden]).unwrap();
        }
        assert_ne!(want, state);
        assert_eq!(runner.read_l1x(&ctx).unwrap().unwrap(), want);
        copy_cell(&ctx, &runner.weights.l1xw, &copy).unwrap();
        assert_eq!(runner.read_l1x(&ctx).unwrap().unwrap().weights, state.weights);
        assert!(copy_cell(&ctx, &OnceCell::new(), &copy).is_err());
    }
}
