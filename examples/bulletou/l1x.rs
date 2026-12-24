//! (パッチ) SFNN の fc_0 (L1) に足す入力 (l1x) と `_l1neg` の、学習プログラム側の処理。
//!
//! - アーキテクチャ名の接尾辞 (`..._l1neg_l1decl_l1kingpos_...`) の読み書き
//! - l1x と一緒に使えない設定とサブコマンドの検査
//! - checkpoint の `l1x.bin` の読み書きと、再開するときの引き継ぎ
//! - nn.bin に書く l1x のブロック
//!
//! 入力の定義と spec は `bulletou_lib::value::sfnn_l1x`、GPU の計算は `bulletou_cuda_cpp::sfnn_l1x` にある。

use super::*;
use bulletou_lib::value::sfnn_l1x::{
    SFNN_L1X_GROUP_BITS, sfnn_l1x_progress_buckets, sfnn_l1x_split_suffix, sfnn_l1x_suffix, sfnn_l1x_validate,
    sfnn_l1x_with_progress,
};
#[cfg(feature = "cuda-cpp-backend")]
use bulletou_lib::value::sfnn_l1x::{
    SfnnL1xBlock, sfnn_l1x_blocks, sfnn_l1x_dims, sfnn_l1x_group_offset, sfnn_l1x_hash_xor, sfnn_l1x_words,
    sfnn_l1x_write_bits,
};

/// 接尾辞の一覧 (エラー文に使う)。
const L1X_SUFFIXES: &str =
    "`_l1decl` / `_l1kingpos` / `_l1hand` / `_l1progressN` / `_l1pawnfile` / `_l1pawnrank`";

// ----- アーキテクチャ名 -----

impl NnueArch {
    pub(super) fn has_sfnn_l1x(self) -> bool {
        self.sfnn_l1x_spec() != 0
    }

    /// fc_0 に足す入力の spec (SFNN でなければ 0)。
    pub(super) fn sfnn_l1x_spec(self) -> u32 {
        if self.family == NnueArchFamily::Sfnn { self.sfnn_l1x } else { 0 }
    }

    /// `_l1neg` か (SFNN でなければ false)。
    pub(super) fn sfnn_l1neg(self) -> bool {
        self.family == NnueArchFamily::Sfnn && self.sfnn_l1neg
    }

    /// `SfnnForwardShape` に入れる、このパッチの情報。
    #[cfg(feature = "cuda-cpp-backend")]
    pub(super) fn sfnn_l1_ext(self) -> bulletou_cuda_cpp::SfnnL1Ext {
        bulletou_cuda_cpp::SfnnL1Ext { l1_neg: self.sfnn_l1neg(), l1x_spec: self.sfnn_l1x_spec() }
    }

    /// `_l1neg` か l1x の付いた名前。どちらもなければ None (本家の名前のまま)。
    pub(super) fn cli_name_with_l1_suffixes(self) -> Option<String> {
        if !self.has_sfnn_l1x() && !self.sfnn_l1neg() {
            return None;
        }
        let plain = Self { sfnn_l1x: 0, sfnn_l1neg: false, ..self };
        let neg = if self.sfnn_l1neg() { "_l1neg" } else { "" };
        Some(format!("{}{neg}{}", plain.cli_name(), sfnn_l1x_suffix(self.sfnn_l1x)))
    }
}

/// 名前の最後の `_l1neg` か l1x の接尾辞を 1 つ読み、残りは `NnueArch::from_str` に任せる (接尾辞は順不同)。
/// どちらも付いていなければ None。
pub(super) fn parse_arch_suffix(s: &str) -> Result<Option<NnueArch>, String> {
    let strip = |suffix: &str| {
        let base = s.len().checked_sub(suffix.len()).filter(|&n| n > 0 && s.is_char_boundary(n))?;
        s[base..].eq_ignore_ascii_case(suffix).then_some(&s[..base])
    };
    if strip("_ek").is_some() {
        return Err(format!(
            "invalid arch `{s}`: `_ek` was removed; use `_l1decl` and/or `_l1kingpos` (e.g. `..._l1decl_l1kingpos`)"
        ));
    }
    let parse_base = |base: &str, suffix: &str| -> Result<NnueArch, String> {
        let arch: NnueArch = base.parse()?;
        if arch.family != NnueArchFamily::Sfnn {
            return Err(format!("invalid arch `{s}`: `{suffix}` is only supported for SFNN"));
        }
        Ok(arch)
    };
    if let Some(base) = strip("_l1neg") {
        let mut arch = parse_base(base, "_l1neg")?;
        if arch.sfnn_l1neg {
            return Err(format!("invalid arch `{s}`: `_l1neg` is given twice"));
        }
        arch.sfnn_l1neg = true;
        return Ok(Some(arch));
    }
    let Some((base_len, part)) = sfnn_l1x_split_suffix(s) else { return Ok(None) };
    let invalid = |err: String| format!("invalid arch `{s}`: {err}");
    let suffix = &s[base_len..];
    sfnn_l1x_validate(part).map_err(invalid)?;
    let mut arch = parse_base(&s[..base_len], suffix)?;
    if arch.sfnn_l1x & part & SFNN_L1X_GROUP_BITS != 0 {
        return Err(format!("invalid arch `{s}`: `{suffix}` is given twice"));
    }
    if arch.has_compact_sfnn_l1() {
        return Err(format!("invalid arch `{s}`: `{suffix}` does not support common+shard L1"));
    }
    let n = sfnn_l1x_progress_buckets(part);
    arch.sfnn_l1x = if n > 0 { sfnn_l1x_with_progress(arch.sfnn_l1x, n) } else { arch.sfnn_l1x | part };
    // 組み合わせとして正しいか (`_l1pawnfile` と `_l1pawnrank` は一緒に使えない、など)
    sfnn_l1x_validate(arch.sfnn_l1x).map_err(invalid)?;
    Ok(Some(arch))
}

/// 学習するアーキテクチャの l1x の spec (NNUE / SFNN 以外の学習でも呼べる)。
fn l1x_spec(args: &Args) -> u32 {
    args.train_arch().and_then(TrainArch::nnue_arch).map_or(0, NnueArch::sfnn_l1x_spec)
}

// ----- 使えない組み合わせの検査 -----

/// l1x に対応していない処理 `what` の入口で呼ぶ。
///
/// 対応していない処理をここで止め忘れても、l1x の重みがないままの推論は `bulletou_cuda_cpp` が、
/// nn.bin の書き出しは `L1xExport::new` がエラーにする。
pub(super) fn reject(arch: NnueArch, what: &str) -> Result<(), String> {
    if arch.has_sfnn_l1x() {
        return Err(format!("{what} does not support SFNN extra L1 inputs ({L1X_SUFFIXES}): --arch {}", arch.cli_name()));
    }
    Ok(())
}

/// l1x の学習で使えない設定を弾く。`Args::validate_arch_flags` から呼ぶので、
/// epoch ごとに変わる設定も、すべての epoch について学習を始める前に調べる。
pub(super) fn validate_args(args: &Args) -> Result<(), String> {
    if l1x_spec(args) == 0 {
        return Ok(());
    }
    let bad: Vec<&str> = [
        (args.sfnn_bn_ft || args.sfnn_bn_l1 || args.sfnn_bn_l2 || args.sfnn_bn_qat, "BatchNorm (--sfnn-bn-*)"),
        (args.sfnn_gptq, "--sfnn-gptq"),
        (args.quantized_validation_exact, "--quantized-validation-exact"),
        (args.lr_schedule == LrScheduleKind::Plateau, "--lr-schedule plateau"),
    ]
    .into_iter()
    .filter_map(|(used, name)| used.then_some(name))
    .collect();
    if bad.is_empty() {
        return Ok(());
    }
    Err(format!("SFNN extra L1 inputs ({L1X_SUFFIXES}) do not support: {}", bad.join(", ")))
}

// ----- 進行度 (`_l1progressN`) -----

/// `_l1progressN` の N (なければ 0)。
pub(super) fn l1progress_buckets(args: &Args) -> usize {
    sfnn_l1x_progress_buckets(l1x_spec(args))
}

/// 進行度のパラメーター (progress.bin) を使うか。LayerStack の progressN か `_l1progressN` があるとき。
/// どちらも学習中は固定 (hard-bucket fixed) で、checkpoint の progress.bin に書き出す。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn uses_progress_params(args: &Args) -> bool {
    let layerstack = args.effective_layerstack().unwrap_or(LayerStackMode::Kingrank3by3);
    layerstack.progress_bucket_count() > 1 || l1progress_buckets(args) > 0
}

/// 起動時に表示する、進行度の区間の数。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn progress_buckets_label(args: &Args, layerstack_buckets: usize) -> String {
    match (layerstack_buckets, l1progress_buckets(args)) {
        (stack, 0) => format!("{stack}"),
        (0 | 1, n) => format!("{n} (l1progress only)"),
        (stack, n) => format!("{stack} (LayerStack), {n} (l1progress)"),
    }
}

// ----- 検証のバッチ -----

/// 検証用のバッチに、l1x の bit を足す (`spec` が 0 なら何もしない)。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn add_validation_bits(
    batch: &mut bulletou_lib::value::FastBatchHost,
    spec: u32,
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    progress_params: Option<&ShogiSfnnProgressQ16Params>,
) -> Result<(), String> {
    if spec == 0 {
        return Ok(());
    }
    if sfnn_l1x_progress_buckets(spec) > 0 && progress_params.is_none() {
        return Err("SFNN l1progressN validation requires fixed progress params".to_string());
    }
    let words = sfnn_l1x_words(spec);
    let mut bits = vec![0_i32; words * positions.len()];
    for (position, out) in positions.iter().zip(bits.chunks_exact_mut(words)) {
        sfnn_l1x_write_bits(&position.decode(), spec, progress_params, out);
    }
    batch.l1x_bits = Some(bits);
    Ok(())
}

// ----- checkpoint: state.bin の印と l1x.bin -----

/// `state.bin` に入れる印。値は spec。l1x つきで保存した checkpoint にだけある。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) const STATE_RECORD: &str = "nnue/train/l1x_spec";

/// `state.bin` の印に入れる値 (l1x がなければ None で、`state.bin` は本家と同じになる)。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn state_record(weights: &bulletou_cuda_cpp::SfnnTrainWeightsReadback) -> Option<[f32; 1]> {
    // spec は 16 bit なので f32 で正確に表せる
    weights.l1x.as_ref().map(|l1x| [l1x.spec as f32])
}

/// `state.bin` の印を読む (0 = l1x なしで保存したか、印を入れる前の版で保存した)。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn saved_spec(train: &BTreeMap<String, Vec<f32>>) -> u32 {
    train.get("l1x_spec").and_then(|v| v.first()).map_or(0, |&v| v as u32)
}

/// `l1x.bin` の場所 (`state.bin` と同じフォルダ)。
#[cfg(feature = "cuda-cpp-backend")]
fn sidecar_path(state_bin: &Path) -> PathBuf {
    state_bin.with_file_name("l1x.bin")
}

#[cfg(feature = "cuda-cpp-backend")]
const SIDECAR_MAGIC: u32 = 0x314C_4F42; // "BOL1"
#[cfg(feature = "cuda-cpp-backend")]
const SIDECAR_VERSION: u32 = 1;
#[cfg(feature = "cuda-cpp-backend")]
const SIDECAR_HEADER: usize = 24;

/// checkpoint のフォルダ `dir` に `l1x.bin` を書く (l1x のアーキテクチャでなければ何もしない)。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) fn write_sidecar(
    dir: &Path,
    shape: bulletou_cuda_cpp::SfnnForwardShape,
    weights: &bulletou_cuda_cpp::SfnnTrainWeightsReadback,
) -> Result<(), String> {
    match &weights.l1x {
        Some(l1x) if l1x.spec == shape.l1_ext.l1x_spec => write_sidecar_file(&dir.join("l1x.bin"), l1x),
        None if shape.l1_ext.l1x_spec == 0 => Ok(()),
        _ => Err("SFNN l1x checkpoint requires the l1x weights and optimizer state of the same architecture".to_string()),
    }
}

/// `l1x.bin`: magic, version, spec, stacks, l1_out, len,
/// weights[len], momentum[len], velocity[len], slow_params[len] (すべて LE。各配列は `[stack][bit][l1_out]`)。
#[cfg(feature = "cuda-cpp-backend")]
fn write_sidecar_file(path: &Path, l1x: &bulletou_cuda_cpp::SfnnL1xReadback) -> Result<(), String> {
    let len = l1x.weights.len();
    if l1x.momentum.len() != len || l1x.velocity.len() != len || l1x.slow_params.len() != len {
        return Err("SFNN l1x state length mismatch".to_string());
    }
    if sfnn_l1x_dims(l1x.spec) != l1x.dims {
        return Err(format!(
            "SFNN l1x state has {} inputs, but {} has {}",
            l1x.dims,
            sfnn_l1x_suffix(l1x.spec),
            sfnn_l1x_dims(l1x.spec)
        ));
    }
    let per_bit = l1x.stacks * l1x.dims;
    if per_bit == 0 || len % per_bit != 0 {
        return Err("SFNN l1x state length is not a multiple of stacks * inputs".to_string());
    }
    let l1_out = len / per_bit;
    let mut bytes = Vec::with_capacity(SIDECAR_HEADER + 16 * len);
    for v in [SIDECAR_MAGIC, SIDECAR_VERSION, l1x.spec, l1x.stacks as u32, l1_out as u32, len as u32] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for values in [&l1x.weights, &l1x.momentum, &l1x.velocity, &l1x.slow_params] {
        for v in values.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).map_err(|err| format!("failed to write {}: {err}", path.display()))
}

/// `l1x.bin` を読む (spec は保存したときのもの)。
#[cfg(feature = "cuda-cpp-backend")]
fn read_sidecar_file(
    path: &Path,
    shape: bulletou_cuda_cpp::SfnnForwardShape,
) -> Result<bulletou_cuda_cpp::SfnnL1xReadback, String> {
    let bytes = std::fs::read(path).map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    if bytes.len() < SIDECAR_HEADER || u32_at(0) != SIDECAR_MAGIC {
        return Err(format!("{} is not a BulletOu SFNN l1x sidecar", path.display()));
    }
    if u32_at(4) != SIDECAR_VERSION {
        return Err(format!("{}: unsupported l1x sidecar version {}", path.display(), u32_at(4)));
    }
    let spec = u32_at(8);
    let (stacks, l1_out, len) = (u32_at(12) as usize, u32_at(16) as usize, u32_at(20) as usize);
    if spec == 0 || sfnn_l1x_validate(spec).is_err() {
        return Err(format!("{}: unknown l1x input groups {spec:#x}", path.display()));
    }
    let dims = sfnn_l1x_dims(spec);
    if stacks != shape.num_stacks || l1_out != shape.l1_out() {
        return Err(format!(
            "{}: l1x state is for {stacks} stacks x {l1_out} L1 outputs, expected {} x {} (arch mismatch?)",
            path.display(), shape.num_stacks, shape.l1_out()
        ));
    }
    if len != stacks * dims * l1_out || bytes.len() != SIDECAR_HEADER + 16 * len {
        return Err(format!("{}: truncated or oversized l1x sidecar", path.display()));
    }
    let read = |k: usize| -> Vec<f32> {
        let base = SIDECAR_HEADER + 4 * len * k;
        bytes[base..base + 4 * len].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    Ok(bulletou_cuda_cpp::SfnnL1xReadback {
        spec,
        dims,
        stacks,
        weights: read(0),
        momentum: read(1),
        velocity: read(2),
        slow_params: read(3),
    })
}

/// 2 つの spec の同じグループか (同じ種類で、入力の数も同じ。`_l1progressN` は N も同じ)。
#[cfg(feature = "cuda-cpp-backend")]
fn find_block<'a>(blocks: &'a [SfnnL1xBlock], group: &SfnnL1xBlock) -> Option<&'a SfnnL1xBlock> {
    blocks.iter().find(|g| g.bit == group.bit && g.dims == group.dims)
}

/// l1x の状態を `dst_spec` の並びに組み替える。
/// `dst_spec` だけにあるグループは 0 から、`src` だけにあるグループは捨てる。
#[cfg(feature = "cuda-cpp-backend")]
fn remap_state(
    src: &bulletou_cuda_cpp::SfnnL1xReadback,
    dst_spec: u32,
    l1_out: usize,
) -> bulletou_cuda_cpp::SfnnL1xReadback {
    let (src_dims, dst_dims) = (src.dims, sfnn_l1x_dims(dst_spec));
    let src_blocks = sfnn_l1x_blocks(src.spec);
    let common: Vec<_> = sfnn_l1x_blocks(dst_spec)
        .into_iter()
        .filter(|group| find_block(&src_blocks, group).is_some())
        .map(|group| {
            let from = sfnn_l1x_group_offset(src.spec, group.bit).expect("group is in src");
            let to = sfnn_l1x_group_offset(dst_spec, group.bit).expect("group is in dst");
            (from, to, group.dims * l1_out)
        })
        .collect();
    let remap = |values: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; src.stacks * dst_dims * l1_out];
        for stack in 0..src.stacks {
            for &(from, to, n) in &common {
                let s = (stack * src_dims + from) * l1_out;
                let d = (stack * dst_dims + to) * l1_out;
                out[d..d + n].copy_from_slice(&values[s..s + n]);
            }
        }
        out
    };
    bulletou_cuda_cpp::SfnnL1xReadback {
        spec: dst_spec,
        dims: dst_dims,
        stacks: src.stacks,
        weights: remap(&src.weights),
        momentum: remap(&src.momentum),
        velocity: remap(&src.velocity),
        slow_params: remap(&src.slow_params),
    }
}

/// 再開するときの、l1x の optimizer の状態の扱い。ほかの重みと同じにする。
#[cfg(feature = "cuda-cpp-backend")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OptimizerCarry {
    /// そのまま引き継ぐ。
    Keep,
    /// momentum だけを引き継ぐ (`--transfer-radam-momentum`)。
    MomentumOnly,
    /// 消して、重みだけを引き継ぐ (optimizer や factorizer を変えたとき)。
    Reset,
}

#[cfg(feature = "cuda-cpp-backend")]
impl OptimizerCarry {
    fn apply(self, state: &mut bulletou_cuda_cpp::SfnnL1xReadback) {
        match self {
            Self::Keep => {}
            Self::MomentumOnly => {
                state.velocity.fill(0.0);
                state.slow_params.fill(0.0);
            }
            Self::Reset => {
                state.momentum.fill(0.0);
                state.velocity.fill(0.0);
                state.slow_params.clone_from(&state.weights);
            }
        }
    }
}

/// 学習を始めるときの l1x の状態。`build_sfnn_initial_state_for_cuda_cpp` の直後に作り、
/// runner ができたら `enable` を呼ぶ。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) struct StartState {
    spec: u32,
    state: Option<bulletou_cuda_cpp::SfnnL1xReadback>,
    note: String,
}

#[cfg(feature = "cuda-cpp-backend")]
impl StartState {
    /// `auto_resume` は、自動の再開で読む `state.bin`。`--initial-state` があればそちらを使う。
    pub(super) fn new(
        args: &Args,
        initial: &CudaCppSfnnInitialState,
        auto_resume: Option<&Path>,
    ) -> Result<Self, String> {
        let shape = initial.weights.shape;
        let spec = shape.l1_ext.l1x_spec;
        let state_bin = args.initial_state.as_deref().or(auto_resume);
        let carry = if initial.optimizer_states.is_none() {
            OptimizerCarry::Reset
        } else if args.transfer_radam_momentum {
            OptimizerCarry::MomentumOnly
        } else {
            OptimizerCarry::Keep
        };
        let saved_with_l1x = initial.l1x_spec != 0 || args.initial_state.is_none();
        if let Some(path) = state_bin.filter(|_| spec == 0 && initial.l1x_spec != 0) {
            eprintln!(
                "  WARN: {} was saved with {}; this architecture has no extra L1 inputs, so their weights are not used",
                path.display(),
                sfnn_l1x_suffix(initial.l1x_spec)
            );
        }
        let (state, note) = match state_bin.filter(|_| spec != 0) {
            Some(path) => load_sidecar(path, shape, saved_with_l1x, carry)?,
            None => (None, "l1x weights start at 0".to_string()),
        };
        Ok(Self { spec, state, note })
    }

    /// l1x のアーキテクチャなら、runner の l1x を有効にする。
    pub(super) fn enable(
        &self,
        ctx: &bulletou_cuda_cpp::Context,
        runner: &mut bulletou_cuda_cpp::SfnnTrainStepRunner,
    ) -> Result<(), String> {
        if self.spec == 0 {
            return Ok(());
        }
        let dims = sfnn_l1x_dims(self.spec);
        let suffix = sfnn_l1x_suffix(self.spec);
        print_startup_kv("l1x inputs", format!("on: {suffix} ({dims} inputs) -> L1 ({})", self.note));
        runner.enable_l1x(ctx, dims, self.state.as_ref()).map_err(|e| e.to_string())
    }
}

/// `state.bin` の隣の `l1x.bin` を読む。グループの組み合わせが違うときは、共通のグループだけを引き継ぐ。
/// `l1x.bin` がないときは、`saved_with_l1x` ならエラー、そうでなければ (l1x なしの checkpoint から始めるとき) 0 から。
/// 戻り値は (状態, 起動時に表示する説明)。
#[cfg(feature = "cuda-cpp-backend")]
fn load_sidecar(
    state_bin: &Path,
    shape: bulletou_cuda_cpp::SfnnForwardShape,
    saved_with_l1x: bool,
    carry: OptimizerCarry,
) -> Result<(Option<bulletou_cuda_cpp::SfnnL1xReadback>, String), String> {
    let spec = shape.l1_ext.l1x_spec;
    let path = sidecar_path(state_bin);
    if !path.exists() {
        if saved_with_l1x {
            return Err(format!(
                "{} not found: {} was saved with extra L1 inputs, and their weights are in l1x.bin. \
                 Copy l1x.bin from the original checkpoint folder next to state.bin",
                path.display(),
                state_bin.display()
            ));
        }
        eprintln!(
            "  WARN: {} not found; SFNN l1x weights start at 0 (OK when starting from a checkpoint without {})",
            path.display(),
            sfnn_l1x_suffix(spec)
        );
        return Ok((None, format!("no {}; l1x weights start at 0", path.display())));
    }
    let mut state = read_sidecar_file(&path, shape)?;
    let mut notes = Vec::new();
    if state.spec != spec {
        let (src_blocks, dst_blocks) = (sfnn_l1x_blocks(state.spec), sfnn_l1x_blocks(spec));
        for group in &dst_blocks {
            let found = find_block(&src_blocks, group).is_some();
            notes.push(format!("{} {}", group.suffix, if found { "loaded" } else { "starts at 0" }));
        }
        for group in src_blocks.iter().filter(|group| find_block(&dst_blocks, group).is_none()) {
            notes.push(format!("{} dropped", group.suffix));
        }
        eprintln!("  WARN: {} is for {}; {}", path.display(), sfnn_l1x_suffix(state.spec), notes.join(", "));
        state = remap_state(&state, spec, shape.l1_out());
    }
    match carry {
        OptimizerCarry::Keep => {}
        OptimizerCarry::MomentumOnly => notes.push("optimizer momentum transferred".to_string()),
        OptimizerCarry::Reset => notes.push("optimizer state reset, like the other weights".to_string()),
    }
    carry.apply(&mut state);
    let note = if notes.is_empty() { "loaded".to_string() } else { format!("({})", notes.join(", ")) };
    Ok((Some(state), format!("{} {note}", path.display())))
}

// ----- nn.bin -----

/// nn.bin に書く l1x のブロック。l1x がなければ、どの関数も何も足さない。
#[cfg(feature = "cuda-cpp-backend")]
pub(super) struct L1xExport<'a> {
    spec: u32,
    l1_out: usize,
    /// `[stack][bit][l1_out]`
    weights: &'a [f32],
}

#[cfg(feature = "cuda-cpp-backend")]
impl<'a> L1xExport<'a> {
    /// 出力ファイルを作る前に呼ぶ (壊れた重みや、重みの足りない l1x で、既存の nn.bin を消さないため)。
    pub(super) fn new(
        shape: bulletou_cuda_cpp::SfnnForwardShape,
        weights: &'a bulletou_cuda_cpp::SfnnTrainWeightsReadback,
        nn16: bool,
    ) -> Result<Self, String> {
        let spec = shape.l1_ext.l1x_spec;
        let l1_out = shape.l1_out();
        let weights = match &weights.l1x {
            None if spec == 0 => return Ok(Self { spec, l1_out, weights: &[] }),
            None => {
                return Err(format!(
                    "refusing to write nn.bin: the architecture has {}, but its weights were not loaded",
                    sfnn_l1x_suffix(spec)
                ));
            }
            Some(l1x) => l1x.weights.as_slice(),
        };
        if nn16 {
            return Err("SFNN l1x inputs are not supported by the nn16 exporter".to_string());
        }
        let expected = shape.num_stacks * sfnn_l1x_dims(spec) * l1_out;
        if spec == 0 || weights.len() != expected {
            return Err(format!(
                "SFNN l1x weights length {} != expected {expected} for `{}`",
                weights.len(),
                sfnn_l1x_suffix(spec)
            ));
        }
        validate_finite_quantization_inputs(&[("l1xw", weights)])?;
        Ok(Self { spec, l1_out, weights })
    }

    /// アーキテクチャの説明の最後に足す文字列 (`;L1Decl=32` など)。
    pub(super) fn arch_suffix(&self) -> String {
        sfnn_l1x_blocks(self.spec).iter().map(|group| format!(";{}={}", group.arch_key, group.arch_value)).collect()
    }

    /// 各 LayerStack の network hash に xor する値。
    pub(super) fn hash_xor(&self) -> u32 {
        sfnn_l1x_hash_xor(self.spec)
    }

    /// LayerStack `stack` の L1 の重みの後ろに書くバイト列。
    /// グループごとに magic, 入力数, int8[bit][l1_out] (`scale` 倍)。
    pub(super) fn stack_bytes(&self, stack: usize, scale: f32) -> Vec<u8> {
        let dims = sfnn_l1x_dims(self.spec);
        let mut bytes = Vec::new();
        for group in sfnn_l1x_blocks(self.spec) {
            let offset = sfnn_l1x_group_offset(self.spec, group.bit).expect("group is in the spec");
            bytes.extend_from_slice(&group.magic.to_le_bytes());
            bytes.extend_from_slice(&(group.dims as u32).to_le_bytes());
            let base = (stack * dims + offset) * self.l1_out;
            let weights = &self.weights[base..base + group.dims * self.l1_out];
            bytes.extend(weights.iter().map(|&w| sfnn_quantise_i8(w, scale) as u8));
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bulletou_lib::value::sfnn_l1x::{
        SFNN_L1X_DECL, SFNN_L1X_HAND, SFNN_L1X_KINGPOS, SFNN_L1X_PAWNFILE, SFNN_L1X_PAWNRANK,
    };

    /// l1x の重みだけを持つ読み出し (optimizer の状態は 0)。
    #[cfg(feature = "cuda-cpp-backend")]
    fn l1x_readback(spec: u32, stacks: usize, weights: Vec<f32>) -> bulletou_cuda_cpp::SfnnL1xReadback {
        let zeros = vec![0.0; weights.len()];
        bulletou_cuda_cpp::SfnnL1xReadback {
            spec, dims: sfnn_l1x_dims(spec), stacks, weights,
            momentum: zeros.clone(), velocity: zeros.clone(), slow_params: zeros,
        }
    }

    /// 小さなネットワークの、値がすべて 0.01 の重み (l1x なし) と optimizer の状態。
    #[cfg(feature = "cuda-cpp-backend")]
    fn small_weights(
        shape: bulletou_cuda_cpp::SfnnForwardShape,
    ) -> (bulletou_cuda_cpp::SfnnTrainWeightsReadback, bulletou_cuda_cpp::SfnnRangerOptimizerStatesReadback) {
        let v = |n: usize| vec![0.01f32; n];
        let (stacks, out) = (shape.num_stacks, shape.l1_out());
        let weights = bulletou_cuda_cpp::SfnnTrainWeightsReadback {
            l1x: None, l1_revival_flags: 0, l1_last_reset_epoch: Some(0), l1_suppress_until: Some(0),
            l2_revival_flags: 0, revival_rng: Default::default(), batch_norm: Default::default(),
            l0w: v(shape.input_size * shape.ft_size), l0b: v(shape.ft_size),
            l1w: v(stacks * out * shape.ft_size), l1b: v(stacks * out),
            l1fw: None, l1fb: None, l1axw: None, l1axb: None,
            l2w: v(stacks * shape.l2_size * shape.l2_in()), l2b: v(stacks * shape.l2_size),
            l2fw: None, l2fb: None, l2axw: None, l2axb: None,
            l3w: v(stacks * shape.l2_size), l3b: v(stacks),
            l3fw: None, l3fb: None, l3axw: None, l3axb: None,
        };
        let state = |w: &Vec<f32>| bulletou_cuda_cpp::RangerParamStateReadback {
            momentum: vec![0.5; w.len()], velocity: vec![0.25; w.len()], slow_params: w.clone(),
        };
        let optimizer = bulletou_cuda_cpp::SfnnRangerOptimizerStatesReadback {
            l0w: state(&weights.l0w), l0b: state(&weights.l0b), l1w: state(&weights.l1w), l1b: state(&weights.l1b),
            l1fw: None, l1fb: None, l1axw: None, l1axb: None,
            l2w: state(&weights.l2w), l2b: state(&weights.l2b), l2fw: None, l2fb: None, l2axw: None, l2axb: None,
            l3w: state(&weights.l3w), l3b: state(&weights.l3b), l3fw: None, l3fb: None, l3axw: None, l3axb: None,
        };
        (weights, optimizer)
    }

    /// `state.bin` と `l1x.bin` を書いて読み直し、印と、optimizer を変えたときの扱いを確かめる。
    /// l1x の重みがない nn.bin を書こうとしたらエラーになることも確かめる。
    #[cfg(feature = "cuda-cpp-backend")]
    #[test]
    fn checkpoint_mark_optimizer_switch_and_export_guard() {
        let args_for = |arch: &str, optimizer: &str| Args::try_parse_from([
            "bulletou", "--backend", "cuda-cpp", "--teacher", "teacher.bin", "--arch", arch,
            "--sfnn-factorizer", "none", "--ft-factorizer", "false", "--optimizer", optimizer,
        ]).unwrap();
        let name = "SFNN_ka2_64_7_32_l1decl_l1neg";
        let args = args_for(name, "ranger");
        let feature = cuda_cpp_sfnn_feature_kind_from_arch(args.arch()).unwrap();
        let shape = bulletou_cuda_cpp::SfnnForwardShape {
            input_size: feature.input_size_for_args(&args), ft_size: 64, l1_hidden: 7, l1_skip: true,
            l1_ext: args.arch().sfnn_l1_ext(), l2_size: 32, num_stacks: 1, l1_group_count: 1, l1_common_size: 0,
            l1_shard_size: 0, factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0, factorizer_progress_axis: false,
            factorizer_king_hand_pair: false, factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false,
        };
        let dir = std::env::temp_dir().join(format!("bulletou_l1x_checkpoint_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state_bin = dir.join("state.bin");
        let (mut weights, optimizer) = small_weights(shape);
        let write_nn = |path: &Path, weights: &_| write_cuda_cpp_sfnn_nn_bin(path, feature, shape, weights,
            SfnnFactorizerSpec::NONE, SfnnFactorizerAlphaSpec::ONE, None, None, None);

        // l1x の重みがないと、checkpoint も nn.bin も書けない (nn.bin のファイルも作らない)
        assert!(write_sidecar(&dir, shape, &weights).is_err());
        let nn_bin = dir.join("nn.bin");
        assert!(write_nn(&nn_bin, &weights).unwrap_err().contains("_l1decl"));
        assert!(!nn_bin.exists());

        let mut saved = l1x_readback(SFNN_L1X_DECL, 1, (0..32 * shape.l1_out()).map(|i| i as f32 / 512.0).collect());
        saved.momentum.fill(2.0);
        saved.velocity.fill(-3.0);
        saved.slow_params.fill(4.0);
        weights.l1x = Some(saved.clone());
        write_nn(&nn_bin, &weights).unwrap();
        let bytes = std::fs::read(&nn_bin).unwrap();
        let text = String::from_utf8_lossy(&bytes[12..12 + u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize]).into_owned();
        assert!(text.ends_with(";L1Neg=1;L1Decl=32"), "{text}");

        write_sidecar(&dir, shape, &weights).unwrap();
        write_cuda_cpp_sfnn_weights_bin(&state_bin, &weights, &optimizer, None, 1, 1, [1.0, 1.0], &[], None,
            OptimizerKind::Ranger, None).unwrap();
        let start = |arch: &str, optimizer: &str| {
            let mut args = args_for(arch, optimizer);
            args.initial_state = Some(state_bin.clone());
            let initial = load_cuda_cpp_sfnn_initial_state(&state_bin, &args, feature)?;
            assert_eq!(initial.l1x_spec, SFNN_L1X_DECL);
            StartState::new(&args, &initial, None)
        };
        // 同じ optimizer なら、そのまま引き継ぐ
        assert_eq!(start(name, "ranger").unwrap().state.unwrap(), saved);
        // optimizer を変えたら、重みだけを引き継ぐ
        let switched = start(name, "sgd").unwrap().state.unwrap();
        assert_eq!((&switched.weights, &switched.slow_params), (&saved.weights, &saved.weights));
        assert!(switched.momentum.iter().chain(&switched.velocity).all(|&v| v == 0.0));
        // l1x のないアーキテクチャでは使わない (警告だけ)
        assert!(start("SFNN_ka2_64_7_32_l1neg", "ranger").unwrap().state.is_none());
        // 印があるのに l1x.bin がなければエラー
        std::fs::remove_file(dir.join("l1x.bin")).unwrap();
        assert!(start(name, "ranger").err().unwrap().contains("l1x.bin not found"));

        // l1x なしの state.bin には印がなく、l1x つきのアーキテクチャでも 0 から始められる
        weights.l1x = None;
        write_cuda_cpp_sfnn_weights_bin(&state_bin, &weights, &optimizer, None, 1, 1, [1.0, 1.0], &[], None,
            OptimizerKind::Ranger, None).unwrap();
        assert!(!parse_model_weights_bin(&std::fs::read(&state_bin).unwrap()).unwrap().contains_key(STATE_RECORD));
        let mut args = args_for(name, "ranger");
        args.initial_state = Some(state_bin.clone());
        let initial = load_cuda_cpp_sfnn_initial_state(&state_bin, &args, feature).unwrap();
        assert!(StartState::new(&args, &initial, None).unwrap().state.is_none());
        // 自動の再開では、印がなくても l1x.bin が要る (印を入れる前の版の checkpoint)
        args.initial_state = None;
        assert!(StartState::new(&args, &initial, Some(&state_bin)).is_err());
        for file in [state_bin, nn_bin] { std::fs::remove_file(file).unwrap(); }
        let _ = std::fs::remove_dir(&dir);
    }

    /// l1x に対応していないサブコマンドは、接尾辞の順番によらず弾く。
    #[cfg(feature = "cuda-cpp-backend")]
    #[test]
    fn unsupported_subcommands_reject_l1x_in_any_suffix_order() {
        for name in ["SFNN_ka2_64_7_32_l1neg_l1decl", "SFNN_ka2_64_7_32_l1decl_l1neg"] {
            let arch: NnueArch = name.parse().unwrap();
            assert!(reject(arch, "x").unwrap_err().starts_with("x does not support SFNN extra L1 inputs"));
            let average = AverageSfnnStateArgs::try_parse_from(
                ["x", "--arch", name, "--state-bin", "a", "--state-bin", "b", "--output", "o"]).unwrap();
            assert!(run_average_sfnn_state(&average).unwrap_err().starts_with("average-sfnn-state does not"));
            let compare = CompareSfnnQuantizationArgs::try_parse_from(
                ["x", "--arch", name, "--state-bin", "a", "--nn-bin", "b", "--test-teacher", "t"]).unwrap();
            assert!(run_compare_sfnn_quantization(&compare).unwrap_err().starts_with("compare-sfnn-quantization does not"));
            let stats = QuantizedWeightStatsArgs::try_parse_from(["x", "--arch", name, "--nn-bin", "a"]).unwrap();
            assert!(stats.validate_arch_flags().unwrap_err().starts_with("quantized-weight-stats does not"));
            let nerf = NerfArgs::try_parse_from(["x", "--arch", name, "--input", "a", "--output", "o", "--count", "1"]).unwrap();
            assert!(nerf.validate_arch_flags().unwrap_err().starts_with("nerf does not"));
            let export = gptq::ExportArgs::try_parse_from(["x", "--arch", name, "--state-bin", "a", "--settings-file", "b",
                "--epoch", "1", "--calibration-teacher", "c", "--output", "o"]).unwrap();
            assert!(gptq::run(&export).unwrap_err().starts_with("export-gptq does not"));
            let export = export_nn16::ExportNn16Args::try_parse_from(
                ["x", "--arch", name, "--state-bin", "a", "--output", "o"]).unwrap();
            assert!(export_nn16::run(&export).unwrap_err().starts_with("export-nn16 does not"));
            let test = QuantizedTestArgs::try_parse_from(["x", "--arch", name, "--nn-bin", "-", "--test-teacher", "-"]).unwrap();
            assert!(test.validate_arch_flags().unwrap_err().starts_with("quantized-test does not"));
            let calibrate = QuantizedCalibrateArgs::try_parse_from(
                ["x", "--arch", name, "--nn-bin", "a", "--output", "o", "--test-teacher", "t"]).unwrap();
            assert!(run_quantized_calibration(&calibrate).unwrap_err().starts_with("calibrate-nn-bin does not"));
        }
        assert!(reject("SFNN_ka2_64_7_32_l1neg".parse().unwrap(), "x").is_ok());
    }

    /// 途中の epoch から有効になる設定も、使えない組み合わせなら学習を始める前に弾く。
    #[test]
    fn epoch_schedules_are_checked_against_l1x() {
        let path = std::env::temp_dir().join(format!("bulletou_l1x_epoch_test_{}.json", std::process::id()));
        let parse = |arch: &str| {
            std::fs::write(&path, format!(r#"{{"backend":"cuda-cpp","teacher":"t.psv","arch":"{arch}",
                "sfnn_gptq":{{"epoch1":false,"epoch3":true}}}}"#)).unwrap();
            let raw = vec!["bulletou".into(), "--settings-file".into(), path.clone().into_os_string()];
            Args::try_parse_from(expand_settings_file_args(raw).unwrap()).unwrap()
        };
        let args = parse("SFNN_halfka2_1024_7_64_l1decl_l1neg");
        assert!(args_at_epoch(&args, 2).is_ok());
        assert!(args_at_epoch(&args, 3).unwrap_err().contains("do not support: --sfnn-gptq"));
        let args = parse("SFNN_halfka2_1024_7_64_l1neg");
        assert!(args_at_epoch(&args, 3).is_ok());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn sfnn_l1x_weight_decay_option() {
        let arch = "SFNN_halfka2_1024_7_64_k3k3_l1decl";
        let base = ["bulletou", "--backend", "cuda-cpp", "--teacher", "teacher.bin", "--arch", arch];
        let args = Args::try_parse_from(base).unwrap();
        assert!(args.sfnn_l1x_weight_decay);
        #[cfg(feature = "cuda-cpp-backend")]
        assert!(cuda_cpp_sfnn_layer_lr_multipliers(&args, None).l1x_weight_decay);
        let mut argv: Vec<std::ffi::OsString> = base.iter().map(|s| s.into()).collect();
        bulletou_settings_json_value_to_args(Path::new("settings.json"), "sfnn_l1x_weight_decay",
            &serde_json::json!(false), &mut argv).unwrap();
        let off = Args::try_parse_from(&argv).unwrap();
        assert!(!off.sfnn_l1x_weight_decay);
        #[cfg(feature = "cuda-cpp-backend")]
        assert!(!cuda_cpp_sfnn_layer_lr_multipliers(&off, None).l1x_weight_decay);
        let mut argv: Vec<std::ffi::OsString> = base.iter().map(|s| s.into()).collect();
        bulletou_settings_json_value_to_args(Path::new("settings.json"), "sfnn_l1x_weight_decay",
            &serde_json::json!(true), &mut argv).unwrap();
        assert!(Args::try_parse_from(&argv).unwrap().sfnn_l1x_weight_decay);
        assert!(!Args::try_parse_from(base.iter().copied().chain(["--sfnn-l1x-weight-decay", "false"])).unwrap().sfnn_l1x_weight_decay);
    }

    #[test]
    fn sfnn_l1neg_arch_suffix_parses() {
        let neg: NnueArch = "SFNN_halfka2_1024_7_64_l1neg".parse().unwrap();
        assert!(neg.sfnn_l1neg() && !neg.has_sfnn_l1x());
        assert_eq!(neg.layerstack, Some(LayerStackMode::Single));
        assert_eq!(neg.cli_name(), "SFNN_halfka2_1024_7_64_l1neg");
        let plain: NnueArch = "SFNN_halfka2_1024_7_64".parse().unwrap();
        assert!(!plain.sfnn_l1neg());
        assert_ne!(neg, plain);
        // l1x と一緒に使える。名前は `_l1neg` を l1x の前にそろえる (順不同で読める)
        let user = "SFNN_halfka2_1024_7_64_l1neg_l1decl_l1kingpos_l1hand_l1progress8";
        let all: NnueArch = user.parse().unwrap();
        assert!(all.sfnn_l1neg());
        assert_eq!(all.sfnn_l1x_spec(), sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 8));
        assert_eq!(all.cli_name(), user);
        for other in [
            "SFNN_halfka2_1024_7_64_l1decl_l1kingpos_l1hand_l1progress8_l1neg",
            "SFNN_halfka2_1024_7_64_l1decl_l1neg_l1kingpos_l1hand_l1progress8",
            "SFNN_halfka2_1024_7_64_L1NEG_l1decl_l1kingpos_l1hand_l1progress8",
        ] {
            let arch: NnueArch = other.parse().unwrap();
            assert_eq!(arch, all, "{other}");
            assert_eq!(arch.cli_name(), user, "{other}");
        }
        let k3: NnueArch = "SFNN_halfka2_1024_15_64_k3k3_progress8_l1neg".parse().unwrap();
        assert!(k3.sfnn_l1neg());
        assert_eq!(k3.cli_name(), "SFNN_halfka2_1024_15_64_k3k3_progress8_l1neg");
        assert_eq!(k3.cli_name().parse::<NnueArch>().unwrap(), k3);
        // CYF / FT8 の名前にも付けられる
        let cyf: NnueArch = "SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8_l1neg".parse().unwrap();
        assert!(cyf.sfnn_l1neg() && cyf.cyf_ft8);
        let again: NnueArch = cyf.cli_name().parse().unwrap();
        assert_eq!(again.cli_name(), cyf.cli_name());
        assert!(again.sfnn_l1neg() && again.cyf_ft8);
        assert!("SFNN_halfka2_1024_7_64_l1neg_l1neg".parse::<NnueArch>().unwrap_err().contains("twice"));
        assert!("SFNN_halfka2_1024_7_64_l1neg_l1decl_l1neg".parse::<NnueArch>().is_err());
        assert!("NNUE_halfkp_256x2_32_32_l1neg".parse::<NnueArch>().unwrap_err().contains("only supported for SFNN"));
        // 各 LayerStack の network hash は、やねうら王の kSfnnL1NegHashXor で xor する
        assert_eq!(sfnn_network_hash(true), 0x6333_718A ^ 0x7E6A_1D35);
    }

    #[test]
    fn sfnn_l1x_arch_suffix_parses() {
        let decl: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1decl".parse().unwrap();
        assert!(decl.has_sfnn_l1x());
        assert_eq!(decl.sfnn_l1x_spec(), SFNN_L1X_DECL);
        assert_eq!(decl.cli_name(), "SFNN_halfka2_1024_7_64_k3k3_l1decl");
        // CYF / FT8 (上流) は l1x の重みを扱わないので、組み合わせはエラーにする
        for name in [
            "SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8_l1decl",
            "SFNN_halfkahm2_CYF_EK_2304_15_64_k21k21_Progress8_l1progress8",
            "SFNN_FT8_halfkahm2_1024_15_64_k3k3_l1hand",
        ] {
            let err = name.parse::<NnueArch>().expect_err(name);
            assert!(err.contains("CYF / FT8 does not support"), "{name}: {err}");
        }
        // l1x を付けなければ、CYF / FT8 の名前はこれまでどおり読める
        let cyf: NnueArch = "SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8".parse().unwrap();
        assert!(!cyf.has_sfnn_l1x());
        assert!(cyf.cyf_ft8);
        let again: NnueArch = cyf.cli_name().parse().unwrap();
        assert_eq!(again.cli_name(), cyf.cli_name());
        assert!(!again.has_sfnn_l1x() && again.cyf_ft8);
        assert_eq!(decl.layerstack, Some(LayerStackMode::Kingrank3by3));
        assert_eq!(decl.dims(), (1024, 7, 64));
        let kingpos: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1kingpos".parse().unwrap();
        assert_eq!(kingpos.sfnn_l1x_spec(), SFNN_L1X_KINGPOS);
        let hand: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1hand".parse().unwrap();
        assert_eq!(hand.sfnn_l1x_spec(), SFNN_L1X_HAND);
        assert_eq!(hand.cli_name(), "SFNN_halfka2_1024_7_64_k3k3_l1hand");
        let prog: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1progress8".parse().unwrap();
        assert_eq!(prog.sfnn_l1x_spec(), sfnn_l1x_with_progress(0, 8));
        assert_eq!(prog.cli_name(), "SFNN_halfka2_1024_7_64_k3k3_l1progress8");
        assert_eq!(prog.layerstack, Some(LayerStackMode::Kingrank3by3));
        let plain: NnueArch = "SFNN_halfka2_1024_7_64_k3k3".parse().unwrap();
        assert!(!plain.has_sfnn_l1x());
        assert_ne!(decl, plain);
        assert_ne!(decl, kingpos);
        assert_eq!("SFNN_halfka2_1024_7_64_k3k3_L1DECL".parse::<NnueArch>().unwrap().sfnn_l1x_spec(), SFNN_L1X_DECL);
        // LayerStack の progress8 と l1progress16 は別のもの
        let all: NnueArch = "SFNN_halfka2_1024_7_64_progress8_l1decl_l1kingpos_l1hand_l1progress16".parse().unwrap();
        assert_eq!(all.sfnn_l1x_spec(), sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 16));
        assert_eq!(all.layerstack.unwrap().progress_bucket_count(), 8);
        assert_eq!(all.cli_name(), "SFNN_halfka2_1024_7_64_progress8_l1decl_l1kingpos_l1hand_l1progress16");
        // 順番が違ってもよい (名前は決まった順にそろえる)
        let rev: NnueArch = "SFNN_halfka2_1024_7_64_progress8_l1progress16_l1hand_l1kingpos_l1decl".parse().unwrap();
        assert_eq!(rev, all);
        assert_eq!(rev.cli_name(), all.cli_name());
        assert!("SFNN_halfka2_1024_7_64_progress8_ek".parse::<NnueArch>().unwrap_err().contains("removed"));
        assert!("SFNN_halfka2_1024_7_64_progress8_decl".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1decl_l1decl".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1hand_l1kingpos_l1hand".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1progress8_l1progress4".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1progress5".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1progress".parse::<NnueArch>().is_err());
        assert!("NNUE_halfkp_256x2_32_32_l1decl".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_4096_7_64_c0_s1024x4_k3k3_l1kingpos".parse::<NnueArch>().is_err());

        // `_l1pawnfile` / `_l1pawnrank` は `_l1progressN` の後ろに並ぶ。一緒には使えない
        let pf: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1pawnfile".parse().unwrap();
        assert_eq!(pf.sfnn_l1x_spec(), SFNN_L1X_PAWNFILE);
        assert_eq!(pf.cli_name(), "SFNN_halfka2_1024_7_64_k3k3_l1pawnfile");
        let pr: NnueArch = "SFNN_halfka2_1024_7_64_k3k3_l1pawnrank_l1progress8_l1hand_l1kingpos_l1decl".parse().unwrap();
        assert_eq!(
            pr.sfnn_l1x_spec(),
            sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 8) | SFNN_L1X_PAWNRANK
        );
        assert_eq!(pr.cli_name(), "SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank");
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1pawnfile_l1pawnrank".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1pawnrank_l1pawnfile".parse::<NnueArch>().is_err());
        assert!("SFNN_halfka2_1024_7_64_k3k3_l1pawnrank_l1pawnrank".parse::<NnueArch>().is_err());
    }

    /// `l1x.bin` の書き込みと読み込み、グループの組み合わせが違うときの引き継ぎ。
    #[cfg(feature = "cuda-cpp-backend")]
    #[test]
    fn sfnn_l1x_sidecar_roundtrip_and_remap() {
        let base_shape = bulletou_cuda_cpp::SfnnForwardShape {
            l1_ext: Default::default(),
            input_size: 16,
            ft_size: 32,
            l1_hidden: 7,
            l1_skip: true,
            l2_size: 32,
            num_stacks: 3,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let shape = |spec: u32| bulletou_cuda_cpp::SfnnForwardShape {
            l1_ext: bulletou_cuda_cpp::SfnnL1Ext { l1_neg: false, l1x_spec: spec },
            ..base_shape
        };
        let l1_out = base_shape.l1_out();
        let stacks = base_shape.num_stacks;
        // 値 = 配列の種類 * 1e6 + stack * 1e5 + (グループの bit) * 1e3 + グループ内の bit * 10 + o
        // (`_l1progressN` は N も値に入れて、N が違うものと区別する)
        let make = |spec: u32| {
            let dims = sfnn_l1x_dims(spec);
            let values = |kind: usize| {
                let mut v = vec![0.0f32; stacks * dims * l1_out];
                for stack in 0..stacks {
                    for group in sfnn_l1x_blocks(spec) {
                        let off = sfnn_l1x_group_offset(spec, group.bit).unwrap();
                        let tag = group.bit as usize * 1_000 + group.arch_value * 10_000;
                        for k in 0..group.dims {
                            for o in 0..l1_out {
                                v[(stack * dims + off + k) * l1_out + o] =
                                    (kind * 10_000_000 + stack * 1_000_000 + tag + k * 10 + o) as f32;
                            }
                        }
                    }
                }
                v
            };
            bulletou_cuda_cpp::SfnnL1xReadback {
                spec,
                dims,
                stacks,
                weights: values(1),
                momentum: values(2),
                velocity: values(3),
                slow_params: values(4),
            }
        };
        // `make(src)` から `dst` のグループのうち `keep` だけを残したもの (ほかは 0)
        let expect = |dst: u32, keep: &[u32]| {
            let mut e = make(dst);
            let dims = sfnn_l1x_dims(dst);
            for values in [&mut e.weights, &mut e.momentum, &mut e.velocity, &mut e.slow_params] {
                for stack in 0..stacks {
                    for group in sfnn_l1x_blocks(dst) {
                        if keep.contains(&group.bit) {
                            continue;
                        }
                        let off = sfnn_l1x_group_offset(dst, group.bit).unwrap();
                        let base = (stack * dims + off) * l1_out;
                        values[base..base + group.dims * l1_out].fill(0.0);
                    }
                }
            }
            e
        };
        let dir = std::env::temp_dir().join(format!("bulletou_l1x_sidecar_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state_bin = dir.join("state.bin");
        let sidecar = sidecar_path(&state_bin);
        let all = sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 8);

        let load = |shape| load_sidecar(&state_bin, shape, false, OptimizerCarry::Keep);

        // 同じ組み合わせなら、そのまま読める
        write_sidecar_file(&sidecar, &make(all)).unwrap();
        let (loaded, _) = load(shape(all)).unwrap();
        assert_eq!(loaded.unwrap(), make(all));
        // spec と状態の入力の数が合わないと書けない
        assert!(write_sidecar_file(&sidecar, &bulletou_cuda_cpp::SfnnL1xReadback { spec: all, ..make(SFNN_L1X_DECL) }).is_err());

        // 全部 → 一部: 共通のグループだけ取り出す
        for spec in [SFNN_L1X_DECL, SFNN_L1X_KINGPOS, SFNN_L1X_HAND, sfnn_l1x_with_progress(SFNN_L1X_HAND, 8)] {
            let (loaded, note) = load(shape(spec)).unwrap();
            assert_eq!(loaded.unwrap(), make(spec), "{note}");
        }
        // l1progress の N が違うものは引き継がない
        let p16 = sfnn_l1x_with_progress(SFNN_L1X_HAND, 16);
        let (loaded, note) = load(shape(p16)).unwrap();
        assert!(note.contains("_l1progress16 starts at 0") && note.contains("_l1progress8 dropped"), "{note}");
        assert_eq!(loaded.unwrap(), expect(p16, &[SFNN_L1X_HAND]));

        // 一部 → 全部: ないグループは 0 から
        write_sidecar_file(&sidecar, &make(SFNN_L1X_KINGPOS)).unwrap();
        let (loaded, note) = load(shape(all)).unwrap();
        assert!(note.contains("_l1decl starts at 0") && note.contains("_l1kingpos loaded"), "{note}");
        assert_eq!(loaded.unwrap(), expect(all, &[SFNN_L1X_KINGPOS]));

        // shape が違うとエラー、ファイルがなければ 0 から
        assert!(load(bulletou_cuda_cpp::SfnnForwardShape { num_stacks: 4, ..shape(all) }).is_err());
        std::fs::remove_file(&sidecar).unwrap();
        let (loaded, _) = load(shape(all)).unwrap();
        assert!(loaded.is_none());

        // l1x つきで保存した checkpoint なのに l1x.bin がなければエラー
        let err = load_sidecar(&state_bin, shape(all), true, OptimizerCarry::Keep).unwrap_err();
        assert!(err.contains("l1x.bin not found") && err.contains("Copy l1x.bin"), "{err}");

        // optimizer や factorizer を変えたら、ほかの重みと同じく optimizer の状態は消し、重みだけを引き継ぐ
        write_sidecar_file(&sidecar, &make(all)).unwrap();
        let (reset, note) = load_sidecar(&state_bin, shape(all), true, OptimizerCarry::Reset).unwrap();
        let (reset, saved) = (reset.unwrap(), make(all));
        assert!(note.contains("optimizer state reset"), "{note}");
        assert_eq!((&reset.weights, &reset.slow_params), (&saved.weights, &saved.weights));
        assert!(reset.momentum.iter().chain(&reset.velocity).all(|&v| v == 0.0));
        let moved = load_sidecar(&state_bin, shape(all), true, OptimizerCarry::MomentumOnly).unwrap().0.unwrap();
        assert_eq!((&moved.weights, &moved.momentum), (&saved.weights, &saved.momentum));
        assert!(moved.velocity.iter().chain(&moved.slow_params).all(|&v| v == 0.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// l1x (`_l1decl` / `_l1kingpos` / `_l1hand` / `_l1progressN` / `_l1pawnfile` / `_l1pawnrank`) の nn.bin をやねうら王で読めるかの確認用 (手動で実行)。
    /// FT などは 0、L1 の shortcut の出力 (unit 7) にだけ l1x の重みを入れた nn.bin を書く。
    /// `BULLETOU_L1X_EXPORT_DIR=dir cargo test --example bulletou --features cuda-cpp-backend sfnn_l1x_export -- --ignored`
    /// `dir/<接尾辞>/bits{j}/nn.bin` は、bit 8j..8j+7 に 1,2,4,..,64,-128 (/64) を入れたもの。
    /// 接尾辞は `l1decl`、`l1kingpos`、`l1decl_l1kingpos`、`l1hand`、`l1progress8`、`l1progress3`、
    /// `l1decl_l1kingpos_l1hand_l1progress32`、`l1pawnfile`、`l1decl_l1kingpos_l1hand_l1progress32_l1pawnrank`。
    /// 最後の bit{j} が入力の数を超える部分は重みを入れない。
    #[cfg(feature = "cuda-cpp-backend")]
    #[test]
    #[ignore]
    fn sfnn_l1x_export_probe_files() {
        let dir = std::path::PathBuf::from(std::env::var("BULLETOU_L1X_EXPORT_DIR").expect("BULLETOU_L1X_EXPORT_DIR"));
        let feature_kind = CudaCppSfnnFeatureKind::Halfka2;
        let mut shape = bulletou_cuda_cpp::SfnnForwardShape {
            l1_ext: Default::default(),
            input_size: feature_kind.base_input_size(),
            ft_size: 1024,
            l1_hidden: 7,
            l1_skip: true,
            l2_size: 64,
            num_stacks: 9,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let mut weights = bulletou_cuda_cpp::SfnnTrainWeightsReadback {
            l1x: None,
            l1_revival_flags: 0,
            l1_last_reset_epoch: Some(0),
            l1_suppress_until: Some(0),
            l2_revival_flags: 0,
            revival_rng: Default::default(),
            batch_norm: Default::default(),
            l0w: vec![0.0; shape.input_size * shape.ft_size],
            l0b: vec![0.0; shape.ft_size],
            l1w: vec![0.0; cuda_cpp_sfnn_l1w_len_for_shape(shape).unwrap()],
            l1b: vec![0.0; shape.num_stacks * shape.l1_out()],
            l1fw: None,
            l1fb: None,
            l1axw: None,
            l1axb: None,
            l2w: vec![0.0; shape.num_stacks * shape.l2_size * shape.l2_in()],
            l2b: vec![0.0; shape.num_stacks * shape.l2_size],
            l2fw: None,
            l2fb: None,
            l2axw: None,
            l2axb: None,
            l3w: vec![0.0; shape.num_stacks * shape.l2_size],
            l3b: vec![0.0; shape.num_stacks],
            l3fw: None,
            l3fb: None,
            l3axw: None,
            l3axb: None,
        };
        let l1_out = shape.l1_out();
        for spec in [
            SFNN_L1X_DECL,
            SFNN_L1X_KINGPOS,
            SFNN_L1X_DECL | SFNN_L1X_KINGPOS,
            SFNN_L1X_HAND,
            sfnn_l1x_with_progress(0, 8),
            sfnn_l1x_with_progress(0, 3),
            sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 32),
            SFNN_L1X_PAWNFILE,
            sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 32) | SFNN_L1X_PAWNRANK,
        ] {
            shape.l1_ext.l1x_spec = spec;
            let dims = sfnn_l1x_dims(spec);
            for j in 0..dims.div_ceil(8) {
                let mut dw = vec![0.0f32; shape.num_stacks * dims * l1_out];
                for stack in 0..shape.num_stacks {
                    for b in 0..8.min(dims - 8 * j) {
                        let q = if b == 7 { -128.0 } else { f32::from(1u8 << b) };
                        dw[(stack * dims + 8 * j + b) * l1_out + 7] = q / 64.0;
                    }
                }
                weights.l1x = Some(l1x_readback(spec, shape.num_stacks, dw));
                let out = dir.join(&sfnn_l1x_suffix(spec)[1..]).join(format!("bits{j}"));
                std::fs::create_dir_all(&out).unwrap();
                write_cuda_cpp_sfnn_nn_bin(&out.join("nn.bin"), feature_kind, shape, &weights,
                    SfnnFactorizerSpec::NONE, SfnnFactorizerAlphaSpec::ONE, None, None, None).unwrap();
            }
        }
    }

    /// `_l1neg` の書き出しと CPU の整数推論を、やねうら王の `eval` と比べるための probe。
    /// BULLETOU_L1NEG_PROBE_PSV の局面を、乱数の重みの nn.bin (`_l1neg` あり/なし) で評価し、
    /// BULLETOU_L1NEG_PROBE_DIR/{l1neg,plain}/nn.bin と raw.txt (局面ごとの出力 / FV_SCALE 16) を書く。
    #[cfg(feature = "cuda-cpp-backend")]
    #[test]
    #[ignore = "writes probe files for the YaneuraOu comparison (BULLETOU_L1NEG_PROBE_PSV / _DIR)"]
    fn sfnn_l1neg_export_probe_files() {
        use bulletou_lib::shogi::packed_sfen::PackedSfenValue;
        let dir = std::path::PathBuf::from(std::env::var("BULLETOU_L1NEG_PROBE_DIR").expect("BULLETOU_L1NEG_PROBE_DIR"));
        let psv = std::fs::read(std::env::var("BULLETOU_L1NEG_PROBE_PSV").expect("BULLETOU_L1NEG_PROBE_PSV")).unwrap();
        let feature_kind = CudaCppSfnnFeatureKind::Halfka2;
        for (name, l1_neg) in [("l1neg", true), ("plain", false)] {
            let arch: NnueArch = if l1_neg { "SFNN_halfka2_1024_7_64_l1neg" } else { "SFNN_halfka2_1024_7_64" }.parse().unwrap();
            assert_eq!(arch.sfnn_l1neg(), l1_neg);
            let shape = bulletou_cuda_cpp::SfnnForwardShape {
                input_size: feature_kind.base_input_size(), ft_size: 1024, l1_hidden: 7, l1_skip: true, l1_ext: arch.sfnn_l1_ext(),
                l2_size: 64, num_stacks: 1, l1_group_count: 1, l1_common_size: 0, l1_shard_size: 0,
                factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0, factorizer_progress_axis: false,
                factorizer_king_hand_pair: false, factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false,
            };
            // 同じ seed から作る (l2w だけ `_l1neg` の列のぶん長い)
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut uniform = |n: usize, half: f32| -> Vec<f32> {
                (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    ((seed >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0) * half }).collect()
            };
            let weights = bulletou_cuda_cpp::SfnnTrainWeightsReadback {
                l1x: None, l1_revival_flags: 0, l1_last_reset_epoch: Some(0), l1_suppress_until: Some(0),
                l2_revival_flags: 0, revival_rng: Default::default(), batch_norm: Default::default(),
                l0w: uniform(shape.input_size * shape.ft_size, 0.12),
                l0b: uniform(shape.ft_size, 0.4),
                l1w: uniform(cuda_cpp_sfnn_l1w_len_for_shape(shape).unwrap(), 0.6),
                l1b: uniform(shape.num_stacks * shape.l1_out(), 1.3),
                l1fw: None, l1fb: None, l1axw: None, l1axb: None,
                l2w: uniform(shape.num_stacks * shape.l2_size * shape.l2_in(), 0.5),
                l2b: uniform(shape.num_stacks * shape.l2_size, 0.5),
                l2fw: None, l2fb: None, l2axw: None, l2axb: None,
                l3w: uniform(shape.num_stacks * shape.l2_size, 1.0),
                l3b: uniform(shape.num_stacks, 0.5),
                l3fw: None, l3fb: None, l3axw: None, l3axb: None,
            };
            let out = dir.join(name);
            std::fs::create_dir_all(&out).unwrap();
            let path = out.join("nn.bin");
            write_cuda_cpp_sfnn_nn_bin(&path, feature_kind, shape, &weights,
                SfnnFactorizerSpec::NONE, SfnnFactorizerAlphaSpec::ONE, None, None, None).unwrap();
            let q = parse_quantized_sfnn_nn_bin(&path, arch, LayerStackMode::Single).unwrap();
            assert_eq!(q.l1_neg, l1_neg);
            let mut state = QuantizedSfnnThreadState::new(&q);
            let mut text = String::new();
            for record in psv.chunks_exact(40) {
                let mut value = PackedSfenValue::default();
                value.as_bytes_mut().copy_from_slice(record);
                let max = 64;
                let (mut stm, mut nstm) = (vec![-1; max], vec![-1; max]);
                bulletou_lib::game::inputs::fill_halfka2_feature_indices(&value, &mut stm, &mut nstm);
                let batch = bulletou_lib::value::FastBatchHost {
                    l1x_bits: None,
                    layout: bulletou_lib::value::FastBatchLayout { batch_size: 1, max_active: max, output_size: 1, hand_count_dim: 0 },
                    stm, nstm, buckets: vec![0], targets: vec![0.0], weights: vec![1.0], hand_count: None, progress: None,
                };
                let raw = quantized_sfnn_forward_sample(&q, &batch, 0, 7, QuantizedRoundMode::Floor,
                    QuantizedRoundMode::Floor, QuantizedRoundMode::Floor, &mut state).unwrap().raw;
                text.push_str(&format!("{}\n", quantized_final_division(raw, 16, QuantizedRoundMode::Floor)));
            }
            std::fs::write(out.join("raw.txt"), text).unwrap();
        }
    }
}
