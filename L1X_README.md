# fc_0 に足す入力 `_l1decl` / `_l1kingpos` / `_l1hand` / `_l1progressN` / `_l1pawnfile` / `_l1pawnrank`

SFNN の fc_0 (L1) に、FT の出力とは別に 0/1 の入力を足します。

> **パッチの分け方 (2026-12-02)**: やねうら王パッチを、l1x (`YaneuraOu-masterX-l1x`。l1x の高速化も含む) と、
> それ以外の追加パッチ (`YaneuraOu-masterX-extra`) に分けました。
> 本家の最新版に `-l1x` を上書きし、追加パッチも使うときはその上に `-extra` を上書きしてください (順番が大事です)。
> 2 つを上書きしたものは、分ける前のパッチと同じです。追加パッチの説明は、`-extra` の `PATCH_README.md` にあります。
> BulletOu パッチは分けていません (l1x とそれ以外を合わせた 1 つのパッチのままです)。
> (この README の「最新版への移植」の節には、分ける前の記録として l1x 以外の変更のことも書いてあります)
>
> **パッチの分け方 (2026-12-14)**: 追加パッチから、探索木の局面の収集 (`SearchTreeSampleMode`) の部分を
> `YaneuraOu-masterX-SearchTreeSample` に分けました。当てる順番は `-l1x` → `-SearchTreeSample` → `-extra` です。
アーキテクチャ名の最後に付けると有効になります。いくつでも組み合わせられます (`_l1pawnfile` と `_l1pawnrank` は一緒には使えません)。

| 接尾辞 | 内容 | 入力の数 |
|---|---|---|
| `_l1decl` | 入玉宣言 (27 点法) の点数と枚数 | 32 (手番側 16 + 相手側 16) |
| `_l1kingpos` | 双方の玉の段と筋 | 24 (手番側 12 + 相手側 12) |
| `_l1hand` | 双方の持ち駒の枚数 | 76 (手番側 38 + 相手側 38) |
| `_l1progressN` | 進行度 (N = 2, 3, 4, 8, 16, 32) | N − 1 |
| `_l1pawnfile` | 筋ごとの双方の歩の有無 | 18 (手番側 9 + 相手側 9) |
| `_l1pawnrank` | 筋ごとの双方の歩の有無と段 | 144 (手番側 72 + 相手側 72) |

    SFNN_halfka2_1024_7_64_progress8_l1decl_l1kingpos
    SFNN_halfka2_1024_7_64_k3k3_l1hand
    SFNN_halfka2_1024_7_64_k3k3_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnfile
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank

- どの順で書いてもかまいません。
  - 入力の並びと nn.bin のブロックの順は、常に `_l1decl` → `_l1kingpos` → `_l1hand` → `_l1progressN` → `_l1pawnfile` → `_l1pawnrank` です。
  - BulletOu が出力する名前もこの順になります。
- 全部付けると最大 32 + 24 + 76 + 31 + 144 = 307 個です (上限は 512 個)。
- `_l1pawnfile` と `_l1pawnrank` は一緒には使えません。`_l1pawnrank` の各筋の一番下の bit が `_l1pawnfile` と同じ内容だからです。
  - 一緒に指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
- `_l1progressN` は、LayerStack の `_progressN` と一緒に使っても、代わりに使ってもかまいません。
  - 例: `_progress8_l1progress16`、`_k3k3_l1progress8`
  - どちらも同じ progress.bin を使います。
- 前の版の `_ek` は削除しました。
  - `_ek` を指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
  - `_ek` の内容は `_l1decl_l1kingpos` と同じ入力の組です。ただし bit の並びが違うので、`_ek` の nn.bin や checkpoint はそのままでは使えません。

## 入力の定義 (やねうら王と BulletOu で同じ)

どれも温度計の形です。点が足りるほど、玉が前に出るほど、端に寄るほど、低い bit から順に 1 になります。

### `_l1decl` (32 bit)

手番側を bit 0..15、相手側を bit 16..31 とし、それぞれ次の 16 bit です。

| bit | 意味 |
|---|---|
| 0..11 | `d <= {20,15,12,10,8,6,4,3,2,1,0,-2}` |
| 12..15 | `e <= {6,3,1,0}` |

- `d = 必要点 (先手 28 / 後手 27) − 持ち点`
  - 持ち点 = 敵陣三段目以内の自駒 (玉を除く。大駒 5 点・小駒 1 点) + 持ち駒 (大駒 5 点・小駒 1 点)
- `e = 10 − 敵陣三段目以内の自駒 (玉を除く) の数`

### `_l1kingpos` (24 bit)

手番側を bit 0..11、相手側を bit 12..23 とし、それぞれ次の 12 bit です。

| bit | 意味 |
|---|---|
| 0..7 | `r >= {1,2,3,4,5,6,7,8}` |
| 8..11 | `f >= {1,2,3,4}` |

- `r` = その側の玉が、自陣の一番奥の段から何段前に出ているか
  - 0..8。先手なら九段目が 0、一段目が 8
- `f` = その側の玉の 5 筋からの距離
  - 0..4。1 筋と 9 筋が 4
- 玉がいない側 (詰将棋の片玉など) は、12 bit すべて 0 です。

### `_l1hand` (76 bit)

手番側を bit 0..37、相手側を bit 38..75 とし、それぞれ持ち駒の枚数 n について次の 38 bit です。
どの駒も、すべての枚数に bit を置いた温度計です。

| bit | 意味 |
|---|---|
| 0..17 | 歩 `n >= {1..18}` |
| 18..21 | 香 `n >= {1..4}` |
| 22..25 | 桂 `n >= {1..4}` |
| 26..29 | 銀 `n >= {1..4}` |
| 30..33 | 金 `n >= {1..4}` |
| 34..35 | 角 `n >= {1,2}` |
| 36..37 | 飛 `n >= {1,2}` |

- L1 は線形なので、全段階の温度計は one-hot (n 枚のとき 1 bit) と表現力が同じです。
- 違いは学習のしやすさです。珍しい枚数 (金 4 枚など) も、少ない枚数の bit の和になるので学習されやすくなります。

### `_l1progressN` (N − 1 bit)

進行度 v (0..255) を N 区間に分けた `b = min(v × N / 256, N − 1)` について、bit k (0..N−2) が `b >= k + 1` です。

- 進行度 v は、LayerStack の progressN と同じ progress.bin から求めた値です。BulletOu の `shogi_sfnn_progress_0_to_255` と同じです。
- N = 2, 4, 8, 16, 32 の区間は、LayerStack の progressN の区間と同じです。
- N = 3 だけは、`v × 3 / 256` の区間なので、やねうら王の LayerStack の progress3 の区間 (`logit(1/3)`, `logit(2/3)` が境目) とはわずかに違います。
  - `_l1progress3` は、やねうら王と BulletOu で同じ値になります。

### `_l1pawnfile` (18 bit)

手番側を bit 0..8、相手側を bit 9..17 とし、それぞれ次の 9 bit です。

| bit | 意味 |
|---|---|
| f (0..8) | 筋 f に、その側の歩 (成っていない歩) がある |

### `_l1pawnrank` (144 bit)

手番側を bit 0..71、相手側を bit 72..143 とし、それぞれ筋 f (0..8) ごとに次の 8 bit (筋 f の分は bit `f × 8` から) です。

| bit | 意味 |
|---|---|
| f × 8 + k (k = 0..7) | 筋 f にその側の歩があり、`a >= k` |

- `a` = その歩が、その側の自陣の一番奥の段から何段前に出ているか
  - 0..7。先手なら九段目が 0、七段目 (初期配置) が 2、二段目が 7
- k = 0 の bit は「歩がある」なので、`_l1pawnfile` と同じ内容を含みます。
- 例: 初期配置なら、双方とも 9 筋すべて `0b00000111`

### 歩の筋の向き (`_l1pawnfile` と `_l1pawnrank`)

- 筋 f は、手番側から見た筋です。手番側の歩も相手側の歩も、同じ向きで数えます。
  - 手番が先手なら `f = 筋 − 1` (1 筋が 0、9 筋が 8)
  - 手番が後手なら `f = 9 − 筋` (9 筋が 0、1 筋が 8。盤を 180 度回した向き)
  - 同じ f の手番側と相手側の bit は、盤の同じ筋の歩を表します。
- と金は数えません。
- 同じ筋にその側の歩が 2 枚ある (二歩の) 局面では、進んでいるほうの歩を使います (ふつうは起きません)。

### 組み合わせたとき

有効なものを `_l1decl` (32) → `_l1kingpos` (24) → `_l1hand` (76) → `_l1progressN` (N−1) → `_l1pawnfile` (18) → `_l1pawnrank` (144) の順に詰めて並べます。

- 例: `_l1decl_l1kingpos` なら bit 0..31 が `_l1decl`、bit 32..55 が `_l1kingpos`
- 例: `_l1hand_l1progress8` なら bit 0..75 が `_l1hand`、bit 76..82 が `_l1progress8`
- 例: `_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank` なら bit 139..282 が `_l1pawnrank`

## nn.bin の形式

各 LayerStack で、fc_0 (l1b, l1w) のすぐ後ろに、有効なものごとに次のブロックを置きます (上の並びの順)。

    u32 magic
    u32 入力数
    int8 w[入力数][fc_0 の出力数]   (重み × 64。fc_0 の出力に 127 × w を足す)

| | magic | 入力数 | network hash の xor |
|---|---|---|---|
| `_l1decl` | `0x4344314C` ("L1DC") | 32 | `0x1DEC1A12` |
| `_l1kingpos` | `0x504B314C` ("L1KP") | 24 | `0x2B9F0C47` |
| `_l1hand` | `0x4448314C` ("L1HD") | 76 | `0x4A3D5E61` |
| `_l1progressN` | `0x4750314C` ("L1PG") | N − 1 | `0x6B1F2C00 ^ N` |
| `_l1pawnfile` | `0x4650314C` ("L1PF") | 18 | `0x3C5A7E19` |
| `_l1pawnrank` | `0x5250314C` ("L1PR") | 144 | `0x5D2B91E3` |

- 各 LayerStack の network hash は、`0x6333718A` に、有効なものの値をすべて xor したものです。
- 組み合わせの違う nn.bin を取り違えて読ませると、読み込みエラーになります。
- アーキテクチャ文字列の最後には、`;L1Decl=32`、`;L1KingPos=24`、`;L1Hand=76`、`;L1Progress=N`、`;L1PawnFile=18`、`;L1PawnRank=144` が付きます (読み込み時には見ていません)。

## やねうら王

    make -j normal TARGET_CPU=SANDYBRIDGE YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8 COMPILER=clang++

- `TARGET_CPU=SANDYBRIDGE` は追加パッチ (`-extra`) の `Makefile` で増えるものです。`-l1x` だけのときは、本家にある `SSE42` や `AVX2` などを使ってください。

- progressN か `_l1progressN` のときは、`EvalDir` に `nn.bin` と `progress.bin` を置きます。
- 変更したファイル:
  - `tools/build/nnue_arch_gen.py`
  - `tools/build/nnue_dummy_gen.py`: `_L1DECL` / `_L1KINGPOS` / `_L1HAND` / `_L1PROGRESSN` / `_L1PAWNFILE` / `_L1PAWNRANK` のダミーを作れます。
  - `source/nnue/architectures/sfnn_network.h`
  - `source/nnue/network.cpp` (bit の計算 `l1x_bits_for_nnue()` はここ)
  - `source/nnue/network.h`、`source/nnue/nnue_accumulator.h`、`source/nnue/nnue_test_command.cpp`
    - 進行度を使う条件を、`NNUE_SFNN_USES_PROGRESS` (LayerStack の progressN か `_l1progressN`) にしました。
    - これで `_l1progressN` だけのときも、progress.bin を読み、進行度の差分計算を使います。
- fc_0 の SIMD 経路には手を入れていません。fc_0 の出力に後から足しています。
  - 整数の結果は、fc_0 の入力を増やしたのと同じです。
- 評価時には bit を作りません。どの入力も温度計の区間を並べたもの (立っている bit は区間ごとに下から n 個) なので、
  区間ごとの n だけを求め、読み込み時に作っておいた「その区間の下から n 個の重みの和 (127 倍)」を区間ごとに 1 回足します。
  整数の結果は bit ごとに足すのと同じです (下の「l1x の高速化」を参照)。
- nn16 (`ENABLE_SFNN_16BIT_WEIGHT`) は、本家のやねうら王から削除されました。
  - そのため、BulletOu の `export-nn16` で書き出した nn16.bin は、今のやねうら王では読めません。

## BulletOu

    --arch SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8 --sfnn-progress-bin D:\path\progress.bin

- `_l1progressN` は、LayerStack の progressN と同じく、学習中は進行度のパラメーターを固定します。
  - パラメーターは `--sfnn-progress-bin` か、再開するときの state.bin から読みます。どちらもないときは、決まった乱数の値になります (LayerStack の progressN と同じ)。
  - checkpoint には progress.bin を書き出します。やねうら王ではこれを `EvalDir` に置きます。
  - LayerStack の progressN がなく `_l1progressN` だけのときも、`--sfnn-progress-bin` を使えます。
- 重みは `[stack][入力][l1_out]` で、0 から始まります。
  - 学習率は L1 の重みと同じ (基準の学習率) です。`--sfnn-freeze-l1` も効きます。
  - 範囲は ±127/64 です。weight decay は L1 の重みと同じく `dense_weight_decay` をかけます (既定は 0 なので、指定しなければかかりません)。
    `--sfnn-l1x-weight-decay false` (設定ファイルでは `"sfnn_l1x_weight_decay": false`) で、追加の入力の重みにだけかけないようにできます。
- L1 QAT、dense QAT、量子化した重みでの検証では、nn.bin と同じ int8 の格子に丸めた重みを使います。
- FT/L1/L2 revival も使えます。
  - 測定には追加の入力も含めます。
  - L1 revival で作り直した unit は、追加の入力の重みと optimizer の状態も 0 に戻します。

### l1x.bin

checkpoint のフォルダと `cuda-cpp-direct` に `l1x.bin` を書きます。中身は追加の入力の重みと Ranger の状態です。

- 再開するときと `--initial-state` のときは、同じフォルダの `l1x.bin` を読みます。
- `l1x.bin` がないときは、警告を出して重みを 0 から始めます。
  - そのため、同じ LayerStack 構成で何も付けていない state.bin から、そのまま始められます。
- `l1x.bin` には、どの組み合わせで学習したかが入っています。組み合わせが違うときは、共通のものだけを引き継ぎます。起動時に警告が出ます。
  - 例: `_l1decl` の checkpoint から `_l1decl_l1kingpos` を始めると、`_l1decl` は引き継ぎ、`_l1kingpos` は 0 から始めます。
  - 例: `_l1decl_l1kingpos` の checkpoint から `_l1kingpos` を始めると、`_l1kingpos` だけを引き継ぎます。
  - `_l1progressN` は N が同じときだけ引き継ぎます (`_l1progress8` から `_l1progress16` には引き継ぎません)。
  - 例: `_l1decl_l1kingpos_l1hand_l1progress8` の checkpoint から `..._l1progress8_l1pawnrank` を始めると、前の 4 つは引き継ぎ、`_l1pawnrank` は 0 から始めます。
  - `_l1pawnfile` と `_l1pawnrank` は別のものとして扱います (`_l1pawnfile` の重みを `_l1pawnrank` には引き継ぎません)。
- この版の `l1x.bin` は、前の版 (`_l1decl` / `_l1kingpos` だけの版) の `l1x.bin` と同じ形式なので、そのまま読めます。
- 前の版の `ek.bin` は読みません。

### 組み合わせられないもの

次のものとは組み合わせられません (起動時にエラーになります)。

- BatchNorm
- common+shard L1
- `--sfnn-gptq`
- `--quantized-validation-exact`
- `--lr-schedule plateau`
- `worker`
- nn.bin を読み書きするサブコマンド (quantized-test / export-nn16 など)

### 前の版から上書きするとき

次のファイルを消してください。残っていてもビルドは通りますが、もう使っていません。

- `EK_README.md` (この `L1X_README.md` に置き換えました)
- `crates/bulletou_lib/src/value/sfnn_ek.rs` (`sfnn_l1x.rs` に置き換えました)
- `crates/bulletou_lib/src/value/sfnn_decl.rs` (さらに前の版のもの。あれば)

## 確認したこと (GPU のない環境で確認しました)

1. bit の定義を、やねうら王と BulletOu (Rust) で比べました。
   - 1580 局面 × 4 つの組み合わせで、すべて一致しました。
     - 局面: 乱数で作った局面と、持ち駒の多い局面
     - 組み合わせ: 全部 + `_l1progress8`、全部 + `_l1progress32`、`_l1hand`、`_l1progress3`
     - 進行度には、重みを大きめの乱数にした progress.bin を使いました。
   - 163 bit のどれも 0 と 1 の両方になりました。
2. やねうら王で、重みの範囲を広げたダミーの nn.bin を使って `bench` (深さ 12、1 スレッド) を比べました。どれも探索結果が完全に一致しました。
   - 重みを 0 にした `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` = 何も付けていない `_k3k3`
   - 重みを 0 にした `_progress8_l1progress8` = 本家の `_progress8` (LayerStack の progressN が変わっていないことの確認)
   - (前の版の確認) `_l1decl_l1kingpos` で片方の重みを 0 にしたもの = もう片方だけのもの
3. やねうら王の `test nn test_accumulator 60` (差分計算と全計算の比較) が通りました。`_k3k3_l1progress8` と、全部 + `_l1progress8` で確認しました。
   - `ENABLE_TEST_CMD` 付きでビルドしたときに使えます。
   - `_l1progressN` だけのときも、進行度の差分計算を調べるようにしました。
4. BulletOu が出力した nn.bin を、7 つの組み合わせそれぞれでやねうら王に読ませました。280 局面で、評価値から逆算した bit がすべて期待どおりでした。
   - 組み合わせ: `_l1decl`、`_l1kingpos`、`_l1decl_l1kingpos`、`_l1hand`、`_l1progress8`、`_l1progress3`、全部 + `_l1progress32`
5. BulletOu の CUDA コードは、ビルドが通るところまで確認しました (nvcc 13.5)。GPU での学習はまだ動かしていません。
   - テストは、GPU を使う 5 件 (本家のままでも同じく失敗する) 以外すべて通りました。
   - `l1x.bin` の書き込み・読み込み・引き継ぎのテストもあります。

確認用の test:

    cargo test -p bulletou_lib --lib sfnn_l1x
    BULLETOU_L1X_SFEN_FILE=positions.txt BULLETOU_L1X_PROGRESS_BIN=progress.bin cargo test -p bulletou_lib --lib sfnn_l1x -- --ignored
    cargo test --example bulletou --features cuda-cpp-backend sfnn_l1x
    BULLETOU_L1X_EXPORT_DIR=dir cargo test --example bulletou --features cuda-cpp-backend sfnn_l1x_export -- --ignored

- `positions.txt` は 1 行 1 局面で、`SFEN<TAB>spec (16 進)<TAB>bit (16 進 64 桁。上位から)` です。
  - spec は、bit 0 = `_l1decl`、bit 1 = `_l1kingpos`、bit 2 = `_l1hand`、bit 3 = `_l1progressN`、bit 8..15 = N です。
  - 例: 全部 + `_l1progress8` は `80f` です。
- `BULLETOU_L1X_PROGRESS_BIN` は、`_l1progressN` を含む行があるときに指定します。

## 最新版への移植 (2026-11-30)

2026-11-30 時点のやねうら王 master (9.96git) と BulletOu shogi-support に合わせました。パッチの内容は変えていません。

- やねうら王で変えたのは、`affine_transform_sparse_input.h` と `network.h` の、本家の変更と重なった数行だけです (include と注釈)。
- BulletOu では、本家の変更に合わせて次のところを直しました。
  - nn.bin の書き出しが「先に重みを全部調べてからファイルを作る」形になったので、l1x の重みもファイルを作る前に調べます (NaN・無限大なら書き出しません)。
  - checkpoint が「state.bin を先に確定してから nn.bin を書き出す」形になったので、`l1x.bin` は state.bin と一緒に先に書きます。
  - L1 revival の後の L1 の学習率の抑制 (本家で追加) は、l1x の重みにもそのまま効きます (l1x の学習率は L1 の重みと同じなので)。
  - SGD で学習率が切り替わるときの momentum の直し方が層ごとになったので、l1x の momentum も L1 の重みと同じ比で直すようにしました。(前の版では直していませんでした)

確認したこと (この移植で):

1. やねうら王の bench (深さ 12、1 スレッド) のノード数が、本家と完全に一致しました。
   - `_k3k3` (本家 SSE42 / パッチ SANDYBRIDGE)、重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8`、
     重み 0 の `_progress8_l1progress8` = 本家の `_progress8`、従来 NNUE (halfkp_256x2-32-32)、駒得 (MaterialLv1 / Lv9)
   - SANDYBRIDGE ビルドに AVX2 / BMI2 の命令が入っていないことも確かめました。
2. `test nn test_accumulator 60` が通りました (全部 + `_l1progress8`、`_k3k3_l1progress8`)。
3. BulletOu が書き出した nn.bin (7 つの組み合わせ) をやねうら王に読ませ、480 局面の評価値から逆算した bit が、BulletOu (Rust) の計算とすべて一致しました (3,360 件。163 bit のどれも 0 と 1 の両方になりました)。
4. BulletOu のテストは、本家のままでも失敗する GPU・環境依存のもの以外すべて通りました (CUDA 13.5 でビルド)。GPU での学習は動かしていません。
5. `MOVE_ORDER_LOG` ビルドのログを fit_move_order.py で読み、検算 (元の式の再現) が全件一致しました。

## 最新版への移植 (2026-12-01)

2026-12-01 時点のやねうら王 master (9.96git) に合わせました。パッチの内容は変えていません。BulletOu はこの移植では触っていません。

本家の主な変更と、パッチとの関係は次のとおりです。

- `YaneuraOuWorker` が `Worker` に統合されました (`yaneuraou-search.cpp`)。
  - パッチが探索に足している 2 か所 (子局面に進む前の差分計算と、`MOVE_ORDER_LOG` のログ) が使う `network[numaAccessToken]`・`accumulatorStack`・`refreshTable`・`mp` は、統合後の `Worker` にもそのまま残っているので、パッチ側の変更はいりませんでした。
- `Makefile` に `DUAL_ENGINE` (SFNN + ふかうら王 CPU 版を 1 つの実行ファイルに入れる実験用) と、テスト用の `DUAL_ENGINE_SMOKE` / `MATE_ENGINE_INSTANCE_SMOKE` が追加されました。
  - パッチの変更 (SANDYBRIDGE、Finny Tables、Full LTO、`STRIP`、`objclean`) とは重ならず、そのまま合わせられました。
- 駒得評価の `add_options()` の引数から `ThreadPool&` がなくなりました (`evaluate_material.cpp`)。パッチの変更 (Lv9 の `compute_eval()` の高速化) とは別の場所です。
- `nnue_test_command.cpp` に `test nn test_leb128` が追加され、`test_accumulator` は network がないエンジンでも落ちないようになりました。パッチの変更 (`NNUE_SFNN_USES_PROGRESS`) とは別の場所です。
- LEB128 (FT の重み) の読み込みが、壊れたファイルを読み込みエラーにするようになりました (`nnue_common.h`)。パッチは FT の読み込みに手を入れていないので、影響はありません。

上の 4 ファイル (`Makefile`、`yaneuraou-search.cpp`、`evaluate_material.cpp`、`nnue_test_command.cpp`) は 3-way マージで、衝突なしで合わせました。ほかのファイルは本家で変わっていないので、パッチのものをそのまま使っています。

確認したこと (この移植で、clang++ 18 の `make normal` で確認しました):

1. bench (深さ 12、1 スレッド、既定の 4 局面) のノード数と読み筋が、本家と完全に一致しました。
   - `_k3k3`: 本家 (SSE42) = パッチ (SANDYBRIDGE) = 重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` (3,255,873 ノード)
   - 本家の `_progress8` = 重み 0 の `_progress8_l1progress8` (2,064,922 ノード)
   - 従来 NNUE (halfkp_256x2-32-32) (333,045 ノード)
   - 駒得 MaterialLv9 (832,359 ノード)、MaterialLv1 (629,998 ノード)
   - ダミーの nn.bin は、本体の重み (fc_0〜fc_2) を ±40 の乱数にし、l1x 有り・無しで本体の重みが同じになるように作りました。
   - l1x の重みを乱数にすると探索結果が変わること (追加の入力が効いていること) と、組み合わせの違う nn.bin が読み込みエラーになることも確かめました。
2. `test nn test_accumulator 60`、`test_leb128`、`test_sparse_affine`、`test_dense_affine`、`test_activation` が通りました (全部 + `_l1progress8`、l1x の重みは乱数)。
3. SANDYBRIDGE のビルドに AVX2 / BMI2 / FMA の命令が入っていないことを確かめました。
4. `MOVE_ORDER_LOG` ビルドでログが書き出されることと、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常ビルドと完全に一致することを確かめました。
   - 既定 (`MOVE_ORDER_LOG_EXPLORE=1`) では学習用に指し手の順を揺らすので、ノード数は変わります。
5. 本家の `tools/build/tests/test_makefile.py` と `test_pgo.py` (25 件) が通りました。
6. パッチ由来のコンパイル警告はありません。
- `DUAL_ENGINE=1` は onnxruntime が必要なので、ビルドしていません。

## 最新版への移植 (2026-12-02)

2026-12-02 時点のやねうら王 master (9.96git) に合わせました。パッチの内容は変えていません。BulletOu・cshogi はこの移植では触っていません (どちらのパッチも、それぞれの最新版にそのまま当たります)。

本家の主な変更と、パッチとの関係は次のとおりです。

- nn16 (`ENABLE_SFNN_16BIT_WEIGHT`、`sfnn_network_16.h`) が削除されました。
  - `nnue_arch_gen.py` で衝突したので、nn16 の分岐を外して `SfnnNetwork<..., kL1xSpec>` だけにしました。
  - `network.cpp` の fc_0 の 2 バイト経路の条件から、`!defined(ENABLE_SFNN_16BIT_WEIGHT)` を外しました (注釈も直しました)。
- `yaneuraou-search.cpp` が `yaneuraou-engine.cpp`・`qsearch_psv.cpp`・`search_tuning.h` に分けられ、`source/search.cpp` はなくなりました。
  - `do_move()` で、本家が足した `#if STOCKFISH` の行 (`ss.captureToAttacked`) と衝突しました。その行の後に、パッチの「子局面に進む前の差分計算」を置きました。
  - `MOVE_ORDER_LOG` のログ (`mp.log_result()`) は、衝突なしで合わせられました。
- `movepick.cpp` の Stockfish 側 (`#if STOCKFISH`) の指し手ループの書き方が変わり、パッチの quiet の高速版 (pass 1 / pass 2) と衝突しました。
  - 高速版をループの前に置き直しました。将棋側の式・しきい値 (-14000、-3560 × depth、see_ge(-75)) は本家でも変わっていません。
- `Makefile` は、本家で増えたソース (`yaneuraou-engine.cpp`、`qsearch_psv.cpp`、`FukauraOuWorker.cpp`) とパッチの変更が重ならず、衝突なしで合わせられました。
- 本家に USI の拡張コマンド `qsearch_psv 入力.psv 出力.psv スレッド数` (PSV の各局面を、qsearch の読み筋の末端の局面に置き換える) が増えました。パッチを当てても使えます。

確認したこと (この移植で。GPU のない Linux、clang++ 18):

1. bench (1 スレッド、既定の 4 局面) のノード数が、パッチなしの本家と完全に一致しました。
   - `_k3k3`: 本家 (SSE42) = パッチ (SANDYBRIDGE) = 重み 0 の `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` (深さ 11 で 451,904 ノード、深さ 14 で 37,992,339 ノード)
   - 従来 NNUE (halfkp_256x2-32-32) (深さ 12 で 333,045 ノード)、駒得 MaterialLv9 (深さ 12 で 832,359 ノード)
2. l1x の重みを乱数にした `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` で、前の版 (b54318d + パッチ) と bench が一致しました (normal で 767,400、tournament で 780,901 ノード)。
3. `test nn test_accumulator 60` が通りました (全部 + `_l1progress8`、l1x の重みは乱数)。
4. `MOVE_ORDER_LOG` ビルドでログが書き出されることと、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常ビルドと一致することを確かめました。
5. `make pgo` (clang++、Full LTO) が通り、できた実行ファイルの bench も tournament ビルドと一致しました。
6. 本家の `tools/build/tests` の test_makefile.py・test_pgo.py・test_stockfish_conditionals.py (32 件) が通りました。
7. `qsearch_psv` の出力が、パッチなしの本家と同じでした (`_k3k3`、従来 NNUE)。
8. ほかに、`SFNN_halfkahm2_1536_15_32_k3k3`、`SFNN_ka2_2048_8_64_progress8`、`_l1kingpos_l1progress8`、詰将棋エンジンがビルドでき、動くことを確かめました。

## 歩の入力 `_l1pawnfile` / `_l1pawnrank` の追加 (2026-12-02)

筋ごとに、手番側と相手側の歩があるかを fc_0 に足す入力を 2 種類追加しました。定義は上の「入力の定義」を見てください。

- `_l1pawnfile` (18 個): 段を持たないパターン。筋ごとに歩があるかだけ。
- `_l1pawnrank` (144 個): 段も持つパターン。筋ごとに歩があるかと、その歩が何段進んでいるか (温度計)。

入力の数の上限を 256 から 512 に増やしました (全部付けると 307 個になるため)。

- やねうら王: bit を入れる u64 を 4 個から 8 個にしました (`kSfnnL1xMaxWords`)。
  - (このあとの「l1x の高速化」で、評価時に bit を作らない形にしたので、この定数はなくなりました。上限は `kSfnnL1xMaxDims` = 512 です)
- BulletOu: GPU に渡す bit を 1 局面あたり i32 8 個から 16 個にしました (`SFNN_L1X_MAX_DIMS` = 512。Rust の 2 か所と CUDA の 1 か所)。
  - 教師バッチのメモリが 1 局面あたり 32 バイト増えます (16384 局面のバッチで 0.5 MB)。
  - `matches_reference_file` の参照ファイルの bit は、16 進 128 桁になりました。spec の bit 4 = `_l1pawnfile`、bit 5 = `_l1pawnrank` です。
- 今までのアーキテクチャの bit の並び・nn.bin・`l1x.bin` は変わっていません。

変更したファイル:

- やねうら王: `sfnn_network.h`、`network.cpp`、`nnue_arch_gen.py`、`nnue_dummy_gen.py`、`L1X_README.md`
- BulletOu: `crates/bulletou_lib/src/value/sfnn_l1x.rs`、`examples/bulletou.rs` (名前の読み取りと説明・テスト)、
  `crates/cuda_cpp/src/lib.rs` と `crates/cuda_cpp/cpp/bulletou_cuda_backend.cu` (上限)、
  `crates/bulletou_lib/src/value/teacher_batch.rs` と `fast_batch.rs` (説明だけ)、`L1X_README.md`

確認したこと (GPU のない Linux、clang++ 18 / rustc):

1. 乱数で指した 1500 局面 (後手番 676) で、やねうら王と BulletOu (Rust) の bit がすべて一致しました。
   - `_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank` (283 bit) と `_l1pawnfile` (18 bit) の 2 通り、計 3000 件。
   - 歩の bit (`_l1pawnfile` の 18 bit、`_l1pawnrank` の 144 bit) は、どれも 0 と 1 の両方になりました。
   - やねうら王の bit は、テスト用に bit を書き出すようにしたビルドで取りました (この変更は含めていません)。
2. 歩の重みを 0 にした nn.bin で、bench が何も付けていない `_k3k3` と一致しました (`_l1pawnfile`、全部 + `_l1progress8_l1pawnrank`)。
   - 重みを乱数にすると探索結果が変わること、組み合わせの違う nn.bin が読み込みエラーになることも確かめました。
3. `test nn test_accumulator` が通りました (全部 + `_l1progress8_l1pawnrank`、重みは乱数)。
4. `_l1pawnrank` の高速化 (筋ごとの重みの和) の前後で、bench の探索結果が一致しました。
5. 今までの `_k3k3_l1decl_l1kingpos_l1hand_l1progress8` の bench も、変更前と一致しました。
6. BulletOu: `cargo test -p bulletou_lib --lib` (304 件) が通りました。歩の bit のテスト (`pawn_bits`) と名前の読み取りのテストを足しました。
   - `examples/bulletou.rs` と CUDA 側の Rust は、型検査 (`cargo check --features cuda-cpp-backend`、テストも含む) までです。GPU での学習と、CUDA のカーネルのビルドはしていません (CUDA 側は上限の数字を変えただけです)。
7. 速さ (bench の深さ 12、1 スレッド。この環境は計測のばらつきが大きいので目安です):
   - `_l1pawnfile` は、付けないときとほぼ同じでした。
   - `_l1pawnrank` は、付けないときより 1 割ほど遅くなりました。(このあとの「l1x の高速化」で速くしました)

## l1x の高速化 (2026-12-02)

やねうら王の評価時の l1x の計算を速くしました。nn.bin の形式、bit の定義、評価値は変わりません。BulletOu は変えていません。

前の版では、局面ごとに bit を作り、立っている bit ごとに fc_0 の出力 (8 個) に 127 × 重みを足していました。
温度計は bit がたくさん立つ (持ち駒の歩 10 枚なら 10 bit) ので、この加算が評価 1 回あたり約 2,200 命令かかっていました。

- どの入力も、温度計の区間を並べたものになっています。区間のなかで立っている bit は、いつも下から n 個です。
  - `_l1decl`: d (12)、e (4) × 2。`_l1kingpos`: r (8)、f (4) × 2。`_l1hand`: 駒ごと 7 区間 × 2。`_l1progressN`: 1 区間。
  - `_l1pawnfile`: 長さ 1 の区間 × 18。`_l1pawnrank`: 長さ 8 の区間 × 18。
  - 全部 + `_l1progress8_l1pawnrank` で 41 区間です。
- 読み込み時に、区間ごとに「下から n 個の重みの和 × 127」の表 (i32) を作っておきます (`SfnnNetwork::build_l1x_table()`)。
  - n = 0 の行は 0 なので、評価時は分岐しないで区間ごとに 1 行足すだけです (`add_l1x()`)。
  - 表の大きさは、全部 + `_l1progress8_l1pawnrank` で LayerStack 1 つあたり 10 KB です。
- 評価時は bit を作らず、区間ごとの n を直接求めます (`network.cpp` の `l1x_counts_for_nnue()`)。
  - `_l1decl` の d、e は表引きにしました。
  - 歩は、Bitboard から筋ごとに 9 bit の列を取り出し、先手なら一番上、後手なら一番下の bit の位置から a を求めます (歩を 1 枚ずつ数えません)。
- 変更したファイル: `source/nnue/architectures/sfnn_network.h`、`source/nnue/network.cpp`

確認したこと:

1. 前の版と、評価値がすべて一致しました。
   - 乱数で指した 1500 局面と、入玉宣言の bit が出るように作った 1500 局面 (敵陣に駒が多い、持ち駒が多い) で、`e` コマンドの評価値を比べました。
   - 全部 + `_l1progress8_l1pawnrank`、全部 + `_l1progress8`、`_l1pawnfile` の 3 通り (l1x の重みは乱数)。
   - 2 つ目の局面集で、`_l1decl` を含め、入力の bit がほぼすべて 0 と 1 の両方になることを確かめました (出なかったのは、持ち駒の歩 11 枚以上などだけ)。
2. bench の探索結果が前の版と一致しました (SANDYBRIDGE、AVX2、AVX512)。`test nn test_accumulator` も通りました (checksum も同じ)。
3. 命令数 (valgrind callgrind。bench の深さ 9、全部 + `_l1progress8_l1pawnrank`、l1x を付けない `_k3k3` との差):
   - 探索部分で l1x のために増える命令数が、前の版の 3.76 億から 1.37 億に減りました (約 64% 減)。
   - 評価 1 回あたりにすると、約 4,400 命令から約 1,600 命令です (このうち約 350 命令は `_l1progress8` の進行度の計算)。
   - そのうち `add_l1x()` は約 2,200 命令から約 430 命令、歩の入力は約 680 命令から約 170 命令になりました。
4. 速さ (bench の深さ 12、1 スレッド、4 回の平均。ばらつきが大きいので目安です):
   - 全部 + `_l1progress8_l1pawnrank`: 433k → 456k nps (+5%)
   - 全部 + `_l1progress8`: 452k → 464k nps (+3%)
   - (参考) l1x を付けない `_k3k3`: 500k nps

## l1x と追加パッチへの分割 (2026-12-02)

やねうら王パッチを、l1x (`YaneuraOu-masterX-l1x`) と、それ以外の追加パッチ (`YaneuraOu-masterX-extra`) に分けました。中身は変えていません。

- `-l1x` は、本家の最新版にそのまま当たります。入っているファイル:
  - `source/nnue/architectures/sfnn_network.h`、`source/nnue/network.cpp` (l1x だけを入れた版)
  - `source/nnue/network.h`、`source/nnue/nnue_accumulator.h`、`source/nnue/nnue_test_command.cpp` (`NNUE_SFNN_USES_PROGRESS` と `value_0_to_255()`)
  - `tools/build/nnue_arch_gen.py`、`tools/build/nnue_dummy_gen.py`、`L1X_README.md`
- `-extra` は、`-l1x` を当てた上に当てます。`sfnn_network.h` と `network.cpp` は、l1x と追加パッチの両方の変更が入った版です。
- BulletOu パッチと cshogi パッチは分けていません。

確かめたこと (GPU のない Linux、clang++ 18):

1. `-l1x` だけ (本家の SSE42 / AVX2) で、分ける前のパッチと同じ結果になりました。
   - bench のノード数: 全部 + `_l1progress8_l1pawnrank` (重みが乱数で 106,656、重みが 0 で 451,904 = 本家の `_k3k3`)、
     全部 + `_l1progress8` (767,400)、`_l1pawnfile` (601,182)、`_k3k3_progress8` (226,282)。どれも深さ 11。
   - `e` コマンドの評価値: 乱数で指した 1500 局面と、入玉宣言の bit が出るように作った 1500 局面で、すべて一致しました
     (全部 + `_l1progress8_l1pawnrank`、全部 + `_l1progress8`、`_l1pawnfile`)。
   - `test nn test_accumulator` が通り、checksum も同じでした。
   - 本家の `tools/build/tests` (test_makefile.py・test_pgo.py・test_stockfish_conditionals.py。32 件) が通りました。
2. 本家 + `-l1x` + `-extra` は、分ける前のパッチと 1 バイトも違いません (README を除く)。

## 最新版への移植 (2026-12-05)

2026-12-04 時点のやねうら王 master (10.00beta) に合わせました。パッチの内容は変えていません。
BulletOu shogi-support と cshogi master は、パッチを作ったときの版 (BulletOu 82a8d34、cshogi 5e9e03d) から変わっていないので、
BulletOu パッチと cshogi パッチはそのまま使えます (BulletOu パッチで変わったのは、この README だけです)。

本家の変更 (11 ファイル) と、パッチとの関係は次のとおりです。

- `-l1x` のファイルは、どれも本家で変わっていません。`-l1x` はそのまま当たります。
- 本家で変わったファイルのうち、パッチと重なったのは `-extra` の 2 ファイルだけです。どちらも 3-way マージで、衝突なしで合わせました。
  - `yaneuraou-search.cpp`: 本家に、探索中に評価した局面を PSV に書き出す機能 (`ENABLE_SEARCH_TREE_SAMPLING`) が増えました。
    - USI オプション `SearchTreeSampleFile` と `SearchTreeSampleRate` (0.0〜1.0) で使います。`EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING` でビルドしたときだけ有効です。
    - 書き出しは `Worker::evaluate()` の中です。パッチの「子局面に進む前の差分計算」は `Eval::evaluate_with_no_return()` を直接呼ぶので、書き出される局面は増えも減りもしません。
    - 書き出す PSV の指し手は 0、勝敗は 0 (引き分け) で、対局の順にも並んでいません。
  - `nnue_feature_transformer.h`: 本家に、AVX2 (AVX-512 なし) の FT の差分計算で次のタイルの重みを先読みする処理が増えました。
    - `NNUE_FT_PACKED8` (AVX2 以上のときだけ) の経路なので、SANDYBRIDGE のビルドでは使われません。パッチの `transform_two_byte()` / `transform_four_byte()` とは別の場所です。
- ほかの本家の変更 (バージョンが 10.00beta に、`sfen_pack()` が const に、Stockfish 用のコードの `#if STOCKFISH` の整理、include の場所) は、パッチと関係ありません。

確認したこと (この移植で。GPU のない Linux、clang++ 18、`make normal`):

1. bench (1 スレッド、既定の 4 局面、`bench 64 1 N default depth`) のノード数が、パッチなしの本家と完全に一致しました。
   - `_k3k3` (深さ 11): 本家 SSE42 = パッチ SANDYBRIDGE = 本家 AVX2 = パッチ AVX2 (1,800,279 ノード)
   - 従来 NNUE (halfkp_256x2-32-32。深さ 12): 27,953,569 ノード
   - 駒得 MaterialLv9 (深さ 12): 832,359 ノード (前の版の記録と同じ)
   - ダミーの nn.bin は、FT の重みを ±15、fc_0〜fc_2 の重みを ±40 の乱数にしたものです。
2. 全部 + `_l1progress8_l1pawnrank` で、前の版 (550a822 + パッチ) と bench が一致しました (深さ 11)。
   - l1x の重みが乱数: 2,207,822 ノード。l1x の重みが 0: 3,110,118 ノード。
3. `ENABLE_SEARCH_TREE_SAMPLING` (`SearchTreeSampleRate=1.0`、深さ 9 の bench) で、本家とパッチ (SANDYBRIDGE) の書き出した PSV が 1 バイトも違いませんでした (393,031 局面)。
   - `ENABLE_SEARCH_TREE_SAMPLING` と `MOVE_ORDER_LOG` を一緒に付けたビルドもでき、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常のビルドと一致しました。
4. SANDYBRIDGE のビルドに AVX2 / BMI2 / FMA の命令が入っていないことを確かめました (`ENABLE_SEARCH_TREE_SAMPLING` / `MOVE_ORDER_LOG` 付きも)。
5. パッチ由来のコンパイル警告はありません (駒得のビルドの `-Winvalid-offsetof` の警告は本家と同じです)。

## 最新版への移植 (2026-12-06)

2026-12-05 時点のやねうら王 master (10.00beta、79fe676) に合わせました。
BulletOu shogi-support と cshogi master は、今回もパッチを作ったときの版 (BulletOu 82a8d34、cshogi 5e9e03d) から変わっていないので、
BulletOu パッチと cshogi パッチはそのまま使えます (BulletOu パッチで変わったのは、この README だけです)。

本家の変更 (15 ファイル) と、パッチとの関係は次のとおりです。

- `-l1x` のファイルは、どれも本家で変わっていません。`-l1x` はそのまま当たります (変わったのはこの README だけです)。
- 本家の変更の中心は、将棋でも「相手の駒の利き」(`Position::threats_by()`) を使うようになったことです。
  - `position.h` / `position.cpp`: `StateInfo` に駒種ごとの相手の利き (`threats[]`) が増え、最初に使うときに計算してキャッシュします。
  - `movepick.cpp`: quiet の手のスコアに「より価値の低い敵駒の利きから逃げる手にボーナス、その利きへ移動する手にペナルティ」
    (`PieceValue[pt] * 20 * (移動元が利きにある - 移動先が利きにある)`) が入りました。捕獲の手の captureHistory は、
    捕獲先に相手の利きがあるかどうかで 2 つに分かれました (`history.h`)。
  - `yaneuraou-search.cpp`: 捕獲先に相手の利きがあったか (`captureToAttacked`) を将棋でも記録し、captureHistory の更新に使います。
    ほかに null move pruning と LMR の調整があります。
  - `GenerateAllLegalMoves` の値の受け渡しが、MovePicker の引数から Position の設定に移りました (`movepick.h`、`position.h`)。
  - そのほかは `#if STOCKFISH` の整理と、threats のキャッシュを確かめるユニットテストの追加 (`testcmd/position_test.cpp`) です。
- 本家で変わったファイルのうち、パッチと重なったのは `-extra` の 5 ファイル
  (`yaneuraou-search.cpp`、`movepick.cpp`、`movepick.h`、`affine_transform_sparse_input.h`、`nnue_feature_transformer.h`) です。
  どれも 3-way マージで、衝突なしで合わせました (マージした結果から本家の変更を逆に戻すと、前の版のパッチと 1 バイトも違いません)。
- ただし `movepick.cpp` だけは、テキストの上では衝突しなくても、そのままでは探索結果が本家と変わります。
  パッチの quiet の高速版 (pass 1 / pass 2) は本家の採点のループより前で終わるので、本家で増えた threat の項が入らないためです。
  pass 1 に本家と同じ式を足しました (本家と同じく、`threatByLesser[]` はループの前で quiet のときだけ計算してあります)。
  - 足さないと、`_k3k3` の bench (深さ 11) が本家の 7,296,002 ノードに対して 2,318,331 ノードになり、最善手も変わります。
- `MOVE_ORDER_LOG` のログに threat の項を記録するようにしたので、ログの形式が v3 ("MOL3"、1 手 44 バイト) になりました。
  - 増えた特徴は `threat_from` / `threat_to` の 2 つで、移動元 / 移動先がより価値の低い敵駒の利きにあれば `PieceValue[pt]`、なければ 0 です
    (成りは、利きは成る前の駒で調べ、値は成った後の駒の価値。pass 1 と同じ判定)。今の式には `20 * (threat_from - threat_to)` が入っています。
  - スクリプト集の `fit_move_order.py`・`analyze_lgbm.py`・`train_move_mlp.py` を v3 に合わせました (v1 / v2 のログもこれまでどおり読めます)。

確認したこと (この移植で。GPU のない Linux、clang++ 18.1、`make normal`):

1. bench (1 スレッド、既定の 4 局面、`bench 64 1 N default depth`) のノード数と最善手が、パッチなしの本家と完全に一致しました。
   - `_k3k3` (深さ 11): 本家 SSE42 = パッチ SANDYBRIDGE (LTO なし・Full LTO) = 本家 AVX2 = パッチ AVX2 (7,296,002 ノード)
   - 従来 NNUE (halfkp_256x2-32-32。深さ 12): 4,855,197 ノード
   - 駒得 MaterialLv9 (深さ 12): 756,820 ノード
   - ダミーの nn.bin は、前回と同じく FT の重みを ±15、fc_0〜fc_2 の重みを ±40 の乱数にしたものです
     (乱数が前回と違うので、ノード数は前回の記録とは比べられません。また、本家の探索が変わったので前の版とも比べられません)。
2. 全部 + `_l1progress8_l1pawnrank` で、l1x の重みを 0 にすると `_k3k3` (本体の重みが同じ nn.bin) と bench が一致しました (7,296,002 ノード)。
   - l1x の重みが乱数: 3,049,630 ノード。組み合わせの違う nn.bin は、読み込みでエラーになりました。
   - `test nn test_accumulator 60` (差分計算と全計算の照合): 60 局・13,771 手で不一致なし。
3. `ENABLE_SEARCH_TREE_SAMPLING` (`SearchTreeSampleRate=1.0`、深さ 9 の bench) で、本家とパッチ (SANDYBRIDGE) の書き出した PSV が 1 バイトも違いませんでした (278,001 局面)。
   - `ENABLE_SEARCH_TREE_SAMPLING` と `MOVE_ORDER_LOG` を一緒に付けたビルドもでき、`MOVE_ORDER_LOG_EXPLORE=0` のときの bench が通常のビルドと一致しました。
4. `MOVE_ORDER_LOG` ビルド: `MOVE_ORDER_LOG_EXPLORE=0` の bench が通常のビルドと一致し、ログが v3 で書き出されました。
   - `fit_move_order.py` の検算 (ログの値と、元の式を Python で計算した値の照合): 2,000,000 手で不一致 0。
   - `fit_move_order.py` が出力した C++ コード (threat の項を含む) を貼ったエンジンがビルドでき、`--check` で 205,336 手が完全に一致しました。
   - `train_move_mlp.py` が出力したヘッダと貼り付けコードを組み込んだエンジンがビルドでき、`--check` で 40,744 手が完全に一致しました。
     前の版のヘッダ (入力 12 個) も `--check` で確かめられます。
5. SANDYBRIDGE のビルドに AVX2 / BMI1 / BMI2 / FMA / F16C / MOVBE / LZCNT の命令が入っていないことを確かめました
   (`_k3k3`、l1x 全部、従来 NNUE、駒得 Lv9、`MOVE_ORDER_LOG`、`ENABLE_SEARCH_TREE_SAMPLING` 付き)。
   - `tzcnt` は出てきますが、本家の SSE42 のビルドにも同じように出ます。コンパイラが `rep bsf` の形で出すもので、Sandy Bridge では `bsf` として動きます。
6. ユニットテスト (`unittest`、本家で増えた threats のテストを含む 140 件) がパッチ版でもすべて通りました。
   本家付属の `tools/build/tests` の `test_makefile.py` (20 件) と `test_stockfish_conditionals.py` (4 件) も通りました。
7. パッチ由来のコンパイル警告はありません (駒得のビルドの `-Winvalid-offsetof` の 3 件は本家と同じです)。
8. 参考: この検証機 (Sandy Bridge ではありません) での `_k3k3` の bench の速さは、本家 SSE42 が平均 346,737 nps、
   パッチ SANDYBRIDGE (Full LTO) が平均 576,264 nps でした (3 回ずつ)。

## 最新版への移植 (2026-12-06 その 2)

2026-12-05 夜の時点のやねうら王 master (10.00beta、b2ce1fb) に合わせました。BulletOu・cshogi は変わっていません。

本家の変更 (15 ファイル + 新しいファイル 2 つ) と、パッチとの関係は次のとおりです。

- 千日手の設定が、実行時の値 (`max_repetition_ply`、既定 16 手) から、ビルド時の定数になりました (`config.h`、`position.h` / `position.cpp`)。
  - `MAX_REPETITION_PLY` (遡る手数): 通常のビルドは 32 手、`make tournament` は 20 手。
  - `ENABLE_QUICK_DRAW` (ルート以前との一致を 2 回目で千日手とする簡易判定): 通常のビルドは 0、`make tournament` は 1。
  - どちらも `EXTRA_CPPFLAGS=-DMAX_REPETITION_PLY=16` のように上書きできます。パッチはこの部分に触れていません。
- `movepick.cpp`: 2 手のときの並べ替えの特別扱いがなくなり、置換表の手の判定が `capture()` から `capture_stage()` になりました。
  `MoveList` の宣言と指し手のループが Stockfish と同じ書き方にまとめられました。
- 新しい評価関数の形式 `NNUE_CYF` (Sirius の評価関数を変換したもの。`nnue/cyf_ft8.h`、`tools/build/convert_sirius_nn.py`) が増えました。
  エディション名は `SFNN_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8` (FT16) と `SFNN_FT8_halfkahm2_CYF_...` (FT8) です。
  `network.cpp`・`nnue_accumulator.h`・`nnue_feature_transformer.h`・`yaneuraou-search.cpp`・`tools/build` の 3 ファイルに、そのための分岐が入りました。
- パッチと重なったのは、`-l1x` の 4 ファイル (`network.cpp`、`nnue_accumulator.h`、`nnue_arch_gen.py`、`nnue_dummy_gen.py`) と、
  `-extra` の 4 ファイル (`movepick.cpp`、`network.cpp`、`nnue_feature_transformer.h`、`yaneuraou-search.cpp`) です。
  - 衝突は 2 か所で、どちらも手で合わせました。
    - `nnue_dummy_gen.py`: 本家の CYF の分岐と、l1x のアーキテクチャ文字列の追加を両方残しました。
    - `movepick.cpp`: 本家が指し手のループの書き方をまとめた場所の直前に、パッチの quiet の高速版があったためです。高速版はそのままです。
  - そのほかは衝突なしで、マージした結果から本家の変更を逆に戻すと、前の版のパッチと 1 バイトも違いません。
- `NNUE_CYF` とパッチの関係
  - `-extra` の「FT の出力と fc_0 の非ゼロの列挙をまとめる」高速化 (AVX2 のない環境用) は、CYF の FT にその関数がないので、
    そのままでは CYF のビルドがコンパイルエラーになりました。`network.cpp` のその経路を `!defined(NNUE_CYF)` のときだけにしました
    (CYF では本家と同じ経路で計算します)。
  - パッチの「子局面に進む前の差分計算」は従来 NNUE (`EVAL_NNUE`) だけが対象なので、本家の CYF 用の同じような処理とは重なりません。
  - l1x の入力は CYF には付けられません (CYF のアーキテクチャ名は寸法が固定で、本家の名前の検査でエラーになります)。

確認したこと (この移植で。GPU のない Linux、clang++ 18.1):

1. bench のノード数と最善手が、パッチなしの本家と完全に一致しました。
   - `_k3k3` (深さ 11): 本家 SSE42 = パッチ SANDYBRIDGE (LTO なし・Full LTO) = 本家 AVX2 = パッチ AVX2 (7,296,002 ノード)
   - `make tournament` の `_k3k3` (深さ 11、千日手は簡易判定・20 手): 本家 SSE42 = パッチ SANDYBRIDGE (931,302 ノード)
   - 従来 NNUE (深さ 12): 4,855,197 ノード。駒得 MaterialLv9 (深さ 12): 756,820 ノード
   - CYF FT16 / FT8 (深さ 9): 本家 SSE42 = パッチ SANDYBRIDGE (137,613 ノード。ダミーの重みは int8 に収まるので、FT16 と FT8 は同じ値になります)
2. l1x 全部入り: l1x の重みを 0 にすると `_k3k3` と一致 (7,296,002 ノード)、乱数で 3,049,630 ノード。
   `-l1x` だけを当てたもの (`-extra` なし) でも同じ値になりました。`test nn test_accumulator 60` は 60 局・13,771 手で不一致なし。
3. `ENABLE_SEARCH_TREE_SAMPLING` で書き出した PSV が、本家とパッチで 1 バイトも違いませんでした (278,001 局面)。
4. `MOVE_ORDER_LOG`: `EXPLORE=0` の bench が通常のビルドと一致し、`fit_move_order.py` の検算は 1,999,978 手で不一致 0。
5. SANDYBRIDGE のビルド (上のすべて、CYF・大会用を含む) に AVX2 / BMI1 / BMI2 / FMA / F16C / MOVBE / LZCNT の命令は入っていません。
6. ユニットテスト (本家で増えた千日手のテストを含む) が、通常のビルドで 146 件、大会用のビルドで 145 件、すべて通りました。
   本家付属の `test_makefile.py` (20 件) と `test_stockfish_conditionals.py` (4 件) も通りました。
7. パッチ由来のコンパイル警告はありません (駒得の `-Winvalid-offsetof` の 3 件は本家と同じ)。
8. スクリプト集は、今回は変更不要でした (千日手はスクリプト側で同一局面 4 回として判定しており、エンジン内部の設定には依存しません)。

## 最新版への移植 (2026-12-06 その 3、BulletOu)

2026-12-03 時点の BulletOu shogi-support (2981925) に合わせました。やねうら王は「その 2」と同じ b2ce1fb、cshogi は変わっていません。

本家の変更は `examples/bulletou.rs` (と調査メモの md 2 つ) だけで、パッチの変更と重なりました。

- 本家の変更の中身
  - LEB128 の読み込みで、要素数より短いデータを、出力の領域を確保する前にエラーにする。
  - LEB128 の書き出しで、長さが u32 を超えるときにエラーにする (これまでは `as u32` で切り捨てていた)。
  - checkpoint の保存にかかった時間を表示する (`[checkpoint-save] ...`)。
  - そのためのテスト 2 件。
- 3-way マージで、衝突は 1 か所でした。checkpoint を保存する関数の先頭に、パッチの「l1x の重みがないときはエラー」の検査と、
  本家の時間の計測の開始が入っていたので、両方残しました (検査のあとに計測を始めます)。
  それ以外は衝突なしで、マージした結果から本家の変更を逆に戻すと、前の版のパッチと同じになります (この衝突の 1 か所を除く)。
- パッチの l1x の重み (`l1x.bin`、nn.bin の l1x のブロック) は LEB128 を使わないので、本家の変更の影響はありません。
- ほかのパッチのファイル (`crates/` の下など) は、本家で変わっていないのでそのままです。

確認したこと (GPU も CUDA もない Linux、Rust 1.97):

1. `cargo test -p bulletou_lib --lib`: 304 件すべて通りました (9 件は既定で無視されるもの)。
2. `cargo check --example bulletou --features cuda-cpp-backend --tests`: エラー・警告なし
   (CUDA のビルドは、中身のない nvcc の代わりで通しました。型検査までです)。
3. `examples/bulletou.rs` のテスト (365 件) を、CUDA の関数を「呼ばれたら止まる」空の関数にして走らせました。
   - パッチなしの本家 (362 件) と結果が同じで、違いはパッチで足した l1x のテスト 3 件 (2 件合格、1 件は既定で無視) だけでした。
   - 本家でも失敗する 3 件 (この環境のため) と、GPU を実際に使う 1 件を除いて、すべて通りました。
   - 本家で増えた LEB128 のテスト 2 件と、`checkpoint_state_survives_nn_export_failure` も通りました。
4. `sfnn_l1x_export_probe_files` (l1x の組み合わせごとに nn.bin を書き出すテスト) で書き出した 89 個の nn.bin が、
   前の版 (82a8d34 + パッチ) で書き出したものと 1 バイトも違いませんでした。
   - そのうち `_l1decl` のものを、やねうら王 b2ce1fb + パッチ (`_k3k3_l1decl`、SANDYBRIDGE) で読み込めることも確かめました。

## 最新版への移植 (2026-12-06 その 4)

2026-12-06 時点のやねうら王 master (b7a0a83) と BulletOu shogi-support (f210989) に合わせました。cshogi は変わっていません。

### やねうら王 (b2ce1fb → b7a0a83)

- 本家の変更は CYF だけです (`cyf_ft8.h`、`nnue_arch_common.py`、テストの追加)。
  CYF の寸法の制限がなくなり、FT の幅 (64 の倍数) と層の段の分け方 (`k21k21` など) を選べるようになりました。
  CYF の追加入力なしの FT8 (`SFNN_FT8_halfkahm2_...`) も書けます。
- パッチのファイルとは重ならないので、パッチのファイルは「その 2」のままで変わりません (変わったのはこの README だけです)。
- CYF の名前の自由度が上がったので、CYF に l1x を付けた名前 (`SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8_l1decl` など) も
  ビルドできるようになりました。やねうら王の側ではこれが正しく動くことを確かめました (下の 2.)。
  ただし、BulletOu では CYF と l1x を組み合わせて学習できません (下の BulletOu の節)。

確認したこと (clang++ 18.1):

1. bench (深さ 9。Sirius と `_k3k3` は 11) のノード数と最善手が、パッチなしの本家と完全に一致しました。
   - `SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8`: 本家 SSE42 = パッチ SANDYBRIDGE = 本家 AVX2 = パッチ AVX2 (468,327 ノード)
   - `SFNN_FT8_halfkahm2_CYF_EK_2304_15_64_k21k21_Progress8`: 64,946 ノード
   - `SFNN_FT8_halfkahm2_1024_15_64_progress8` (CYF の追加入力なし): 951,040 ノード
   - Sirius の実物の重み (`SFNN_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8`、Full LTO。進行度は仮のもの): 152,981 ノード
   - `_k3k3`: 7,296,002 ノード (前回と同じ)
2. CYF + l1x (`..._CYF_EK_1024_15_64_Progress8_l1decl`):
   - l1x の重みを 0 にすると、l1x なしの同じ CYF (本体の重みが同じ nn.bin) と一致しました (468,327 ノード)。乱数にすると 180,205 ノード。
   - `-l1x` だけを当てたもの (`-extra` なし) でも同じ値になりました。
   - `test nn test_accumulator 30`: 30 局・7,207 手で不一致なし。
3. SANDYBRIDGE のビルド (上の CYF のすべて、CYF + l1x) に AVX2 / BMI / FMA などの命令は入っていません。
4. 本家付属の `test_cyf_arch.py` (パッチの `nnue_dummy_gen.py` で読む)、`test_makefile.py`、`test_stockfish_conditionals.py` が通りました。
5. コンパイル警告はありません。

### BulletOu (2981925 → f210989)

- 本家の変更は、CYF (FT8 / FT16、ThreatFull・NEE・EK の入力) の学習と書き出しです
  (`shogi_halfkahm2_cyf.rs`、`fast_cyf_ft8.rs`、`nnue_save_cyf_ft8.rs`、CUDA 側の量子化学習 (QAT) など)。
  設定は `"arch": "SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8"`、`"sfnn_progress_bin"`、`"quantized_validation_exact": true` などです
  (本家の `spec/cyf-ft8-training.md` は日本語が「?」に化けた状態で入っています)。
- パッチと重なったのは 6 ファイル (`examples/bulletou.rs`、`bulletou_cuda_backend.cu`、`cuda_cpp/src/lib.rs`、`value.rs`、
  `teacher_batch.rs`、`export_nn16.rs`) です。
  - `bulletou.rs` 以外の 5 ファイルは衝突なしで、マージした結果から本家の変更を逆に戻すと、前の版のパッチと 1 バイトも違いません。
  - `bulletou.rs` は 5 か所が衝突しました。どれも、パッチの「この機能は l1x に対応していない」の検査と、本家の「この機能は CYF に対応していない」
    の検査 (または CYF の分岐) が同じ場所に入ったもので、両方残しました (アーキテクチャ名を作る関数は、l1x を先に処理します)。
  - 本家で増えた CYF のテスト 7 か所が、パッチで構造体に足した欄 (`l1x_bits`、`l1xw`) を設定していなかったのでコンパイルできませんでした。
    `None` を入れました。
- **CYF / FT8 と l1x は組み合わせられないようにしました。**
  本家の名前の読み取りは、CYF の名前の残りを普通の SFNN として読むので、`_l1decl` などを付けても黙って受け付けてしまいます。
  一方で、本家の CYF の学習と FT8 の書き出しは l1x の重みを扱わないので、そのまま学習すると l1x の重みが抜けた nn.bin になってしまいます。
  名前を読むときに「`_l1decl` / ... are not supported for CYF / FT8 architectures」というエラーにしました (テストも追加)。

確認したこと (GPU も CUDA もない Linux):

1. `cargo test -p bulletou_lib --lib`: 本家 307 件、パッチ 317 件 (パッチのテストの分)、すべて通りました。
2. `cargo check --example bulletou --features cuda-cpp-backend --tests`: エラー・警告なし。
3. `examples/bulletou.rs` のテスト (379 件) を、CUDA の関数を「呼ばれたら止まる」空の関数にして走らせ、パッチなしの本家 (376 件) と同じ結果でした。
   違いはパッチのテスト 3 件だけです (本家でも失敗する 4 件はこの環境のため、GPU を使う 4 件は走らせていません)。
4. `sfnn_l1x_export_probe_files` で書き出した 89 個の nn.bin が、前の版 (2981925 + パッチ) のものと 1 バイトも違いませんでした。

## 最新版への移植 (2026-12-08)

2026-12-07 時点のやねうら王 master (75e074c) と BulletOu shogi-support (90f15af) に合わせました。cshogi は変わっていません。

本家 (やねうら王) の変更と、パッチとの関係は次のとおりです。

- 新しいネットワークの形式 `SFNN2` (`nnue/architectures/sfnn2_network.h`、`nnue/sfnn2_feature_transformer.h`) が増えました。
  エディション名は `SFNN2_...` で、これまでの `SFNN_FT8_...` (CYF の FT8) は `SFNN2` に置き換わって使えなくなりました。
- CYF の FT のファイルが `nnue/cyf_ft8.h` から `nnue/cyf_feature_transformer.h` に変わり、AVX2 のない環境用の差分計算 (SSE2) が本家に入りました。
- **CYF の EK のエディション名が変わりました。** ThreatFull と EK を両方使うときは `..._ThreatFull_NEE_CYF_EK_...` と書きます
  (例: `YANEURAOU_ENGINE_SFNN_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_15_64_Progress8`)。
  前の名前 (`..._NEE_EK_...`) はエラーになります。前の名前で書き出した nn.bin (Sirius を変換したものなど) は、そのまま読み込めます。
- `tools/build/convert_sirius_nn.py` は本家から削除されました (変換済みの nn.bin はそのまま使えます)。
- `tools/build/tests` は `tools/tests` に移りました。
- 探索 (`yaneuraou-search.cpp`) で、fail high のあとの深さの回復の仕方、詰まされのスコアの表示、null move の条件などが変わりました。
  そのため bench のノード数は前の版と変わっています。

パッチと重なったのは、`-l1x` の 4 ファイル (`network.cpp`、`network.h`、`nnue_arch_gen.py`、`nnue_dummy_gen.py`) と、
`-extra` の 4 ファイル (`Makefile`、`yaneuraou-search.cpp`、`network.cpp`、`nnue_feature_transformer.h`)、それと CYF の FT です。

- 衝突は 4 か所で、どれも手で合わせました。
  - `nnue_arch_gen.py`・`nnue_dummy_gen.py`: 本家の SFNN2 の分岐と、l1x の `kL1xSpec` / l1x の重みの書き出しを両方残しました。
    **SFNN2 には l1x を付けられません** (`SFNN2_..._l1decl` などはエラーにしました。SFNN2 は別のネットワークで、l1x の入力の口がないため)。
  - `Makefile`: 本家の `SFNN2_HALFKPE9` 用の設定と、パッチの `SFNN_FAST_UPDATE` の設定を両方残しました。
  - `network.cpp`: 本家の SFNN2 用の経路 (AVX2 / AVX-512) と、パッチの「FT の出力と fc_0 の非ゼロの列挙をまとめる」経路 (AVX2 のない環境) を両方残しました。
- そのほかは衝突なしで、マージした結果から本家の変更を逆に戻すと、前の版のパッチと 1 バイトも違いません。
- CYF の FT (`-extra`) は、ファイルが変わったので新しいファイルに入れ直しました。詳しくは `PATCH_README.md` の「最新版への移植 (2026-12-08)」を見てください。

確認したこと (この移植で。GPU のない Linux、clang++ 18.1):

1. bench のノード数が、パッチなしの本家と一致しました。
   - `_k3k3` (深さ 11): 本家 SSE42 = パッチ SANDYBRIDGE (4,692,128 ノード)
   - l1x 全部入り (`_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank`、深さ 11): `-l1x` だけ = `-l1x` + `-extra`。
     l1x の重みを 0 にすると `_k3k3` と一致 (4,692,128 ノード)、乱数で 5,578,295 ノード。
   - Sirius (`SFNN_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_15_64_Progress8`、深さ 13、前の名前で書き出した nn.bin):
     本家 SSE42 = パッチ SANDYBRIDGE・SSSE3・SSE2・AVX2 (948,330 ノード)
   - SFNN2 (ダミーの重み、深さ 9): `SFNN2_halfkahm2_1024_15_64_Progress8`、`SFNN2_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_15_64_Progress8`
     (SANDYBRIDGE・AVX2)、`SFNN2_halfka2_1024_15_64_k21k21_progress8` で、本家 SSE42 と一致。
   - 従来 NNUE (深さ 12): 5,260,037 ノード。駒得 MaterialLv9 (深さ 12): 450,477 ノード。
2. `test nn test_accumulator 20` の checksum が本家と一致 (Sirius、SFNN2)。ユニットテスト 169 / 169 (本家で増えたものを含む)。
3. SANDYBRIDGE のビルドに AVX2 / BMI1 / BMI2 / FMA などの命令は入っていません。パッチ由来のコンパイル警告はありません。

### BulletOu (90f15af)

本家の変更は、試験用の SFNN2 の学習 (`sfnn2-reference`、`crates/bulletou_lib/src/sfnn2_*.rs`、`crates/cuda_cpp` の `sfnn2_*`) と、
FT8 の飽和の統計・CPU との一致を確かめるテスト、`spec/` の整理です。

- 3-way マージで、衝突は `examples/bulletou.rs` の 3 か所でした。どれも両方残しました。
  - アーキテクチャ名の説明の文字列: 本家の SFNN2 のモジュールの宣言を入れ、説明はパッチの l1x 付きのものにしました。
  - CYF の名前の検査: パッチの「CYF と l1x は組み合わせられない」の検査のあとに、本家の H1 の検査を入れました。
  - `main()` の先頭: パッチの「l1x に対応していないサブコマンドを止める」検査のあとに、本家の `sfnn2-reference` の分岐を入れました。
- 本家で増えたテストの中に、パッチで足した欄 (`FastBatchHost::l1x_bits`、`SfnnTrainWeightsReadback::l1xw`) のない書き方が 2 か所あったので、
  `None` を足しました (前回と同じ対応です)。
- そのほかは衝突なしで、マージした結果から本家の変更を逆に戻すと、前の版のパッチと 1 バイトも違いません。
- SFNN2 の学習は l1x に対応していません (やねうら王側でも SFNN2 と l1x は組み合わせられません)。

確認したこと (GPU も CUDA もない Linux、Rust 1.97):

1. `cargo test -p bulletou_lib --lib`: 本家 319 件合格 (12 件は既定で無視) → パッチ 329 件合格 (13 件は既定で無視)。失敗なし。
2. `examples/bulletou.rs` のテスト (本家 434 件、パッチ 437 件) を 1 件ずつ別のプロセスで、CUDA の関数を「呼ばれたら止まる」空の関数にして走らせました。
   本家と共通の 434 件は結果がすべて同じで、パッチで足した l1x のテスト 3 件は 2 件合格・1 件は既定で無視でした。
   (CUDA の関数を呼んで止まる 4 件と、本家でもこの環境で失敗する 4 件は、本家とパッチで同じ結果です)
3. `sfnn_l1x_export_probe_files` で書き出した 89 個の nn.bin が、前の版 (f210989 + パッチ) のものと 1 バイトも違いませんでした。
4. `cargo build --release --example bulletou --features cuda-cpp-backend` が通りました (CUDA の部分は中身のない nvcc の代わりで通しています)。

## 最新版への移植 (2026-12-09、棚卸し)

やねうら王 master 6c366c3、BulletOu shogi-support 63ddb01 に合わせました。cshogi (5e9e03d) は変わっていないので、cshogi のパッチもそのままです。

棚卸しとして、送っていただいたものを手元の最新と比べました。すべて一致していて、食い違いはありませんでした。

- パッチ開発当時の本家 (やねうら王 75e074c、BulletOu 90f15af、cshogi 5e9e03d)
- 4 つのパッチ (やねうら王の `-l1x`・`-extra`、BulletOu、cshogi)
- スクリプト集 (16 本の .py と、それぞれの .bat)

### やねうら王 (75e074c → 6c366c3)

本家の変更は、SFNN の玉の位置のバケット `k5k5` (25 個。段を 1～3・4～6・7・8・9 段で分ける) の追加と、SFNN2 の高速化
(`sfnn2_feature_transform.h`、`NNZInfo`、FT の差分を視点ごとに進める処理など) です。

- `-l1x` の 4 ファイル (`network.cpp`、`nnue_accumulator.h`、`nnue_test_command.cpp`、`nnue_arch_gen.py`) は衝突なしでマージできました。
- `-extra` は `network.cpp` の 1 か所だけ衝突しました。本家で SFNN2 の FT の関数が `transform_with_nnz(…, Sfnn2Nnz&)` から
  `transform(…, NNZInfo<1024>&)` に変わったので、パッチの分岐の中もそれに合わせました。`cyf_feature_transformer.h` は衝突なしでした。
- l1x は `k5k5` と組み合わせて使えます (`SFNN_halfka2_1024_7_64_k5k5_l1decl_l1kingpos_l1hand_l1progress8` で確認)。

### BulletOu (90f15af → 63ddb01)

本家の変更は、`k5k5`、Stockfish 2026 の損失と詰みの評価値の写像 (`stockfish_2026_loss.rs`、`StockfishMateRemap`)、SFNN2 の学習の高速化です。

- パッチの 5 ファイル (`value.rs`、`teacher_batch.rs`、`bulletou_cuda_backend.cu`、`cuda_cpp/src/lib.rs`、`examples/bulletou.rs`) はどれも衝突なしでマージでき、
  手で直す所もありませんでした。

### 確認したこと (GPU のない Linux、clang++ 18.1、Rust 1.97)

衝突なしでマージしたファイルは、本家の変更を逆に戻すと前の版のパッチと 1 バイトも違いませんでした。

1. やねうら王: bench のノード数が、パッチなしの本家と一致しました。
   - `_k3k3` (深さ 11): 4,692,128 ノード
   - `_k5k5` (ダミー、深さ 11): 455,133 ノード
   - l1x 全部入り (`_k3k3_..._l1pawnrank`、深さ 11): `-l1x` だけ = `-l1x` + `-extra`。乱数 5,578,295 ノード、l1x の重み 0 で 4,692,128 ノード (`_k3k3` と一致)
   - l1x と `k5k5` (ダミー、深さ 11): 357,792 ノード
   - Sirius (深さ 13): 本家 SSE42 = パッチ SANDYBRIDGE・SSSE3・SSE2・AVX2 (948,330 ノード)
   - SFNN2 (値の幅を広げたダミー、深さ 10): `SFNN2_halfkahm2_1024_15_64_Progress8` (SANDYBRIDGE・AVX2) 524,807 ノード、
     `SFNN2_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_15_64_Progress8` (SANDYBRIDGE・AVX2) 591,442 ノード、
     `SFNN2_halfka2_1024_15_64_k21k21_progress8` 1,109,894 ノード
     (本家のダミーの作り方では値が -1～1 しかなく、どの形式でも同じノード数になって確認にならないので、値の幅を広げたダミーを使いました)
   - 従来 NNUE (深さ 12): 5,260,037 ノード。駒得 MaterialLv9 (深さ 12): 450,477 ノード
2. やねうら王: `test nn test_accumulator 20` の checksum が本家と一致しました (Sirius、SFNN2)。ユニットテストは 169 / 169 件通りました。
   SANDYBRIDGE のビルドに AVX2 / BMI1 / BMI2 / FMA などの命令は入っていません。
3. BulletOu: `cargo test --lib` は本家 325 件合格 → パッチ 335 件合格で、失敗はありませんでした。
   `examples/bulletou.rs` のテスト (本家 442 件、パッチ 445 件) を 1 件ずつ別のプロセスで走らせると、本家と共通の 442 件は結果がすべて同じでした。
   パッチの l1x のテスト 3 件は、2 件合格・1 件は既定で無視でした。
   `sfnn_l1x_export_probe_files` で書き出した 89 個の nn.bin は、前の版のものと 1 バイトも違いませんでした。

## 最新版への移植 (2026-12-10)

BulletOu shogi-support の新しい版 (2026-12-08 18:33 のファイル) に合わせました。
やねうら王 (6c366c3) と cshogi (5e9e03d) は前回から変わっていないので、やねうら王の `-l1x`・`-extra` と cshogi のパッチはそのままです。

棚卸しとして、送っていただいたもの (パッチ開発当時の本家 3 つ、4 つのパッチ、スクリプト集) を手元の最新と比べました。
すべて一致していました (スクリプト集の `yaneuraou_psv_scale.py` は、ほかの会話で作ったもので、手元にはありませんでした)。

### BulletOu (63ddb01 → 666857c、2026-12-08 版)

本家の変更は、SFNN の weight decay を Stockfish と同じくグループ別にしたことと、FT の特徴グループ別の学習率です
(`spec/ft8/stockfish-grouped-weight-decay.md`、`spec/ft8/stockfish-ft-learning-rates.md`)。

- 新しい設定と既定値:
  - `ft_weight_decay` 0.02 (FT の入力特徴)、`virtual_ft_weight_decay` 0.02 (FT factorizer の共有特徴)、
    `dense_weight_decay` 0 (L1 以降)、`factorized_weight_decay` 0.00004 (L1 以降の factorizer)。bias にはかけません。
  - `ft_bucket_lr_mult` 0.25 (玉のバケット付きの FT の重み)、`threat_lr_mult` 0.5 (ThreatFull の FT の重み)。
    `halfka2` の FT はすべて玉のバケット付きなので、**FT の学習率は既定で 0.25 倍**になります (factorizer の共有重みと bias は 1 倍)。
- 廃止された設定: `optimizer_weight_decay`、`sfnn_ft_lr_mult`、`sfnn_l1_lr_mult`、`sfnn_l2_lr_mult`
  (設定ファイルに残っているとエラーで止まります。コマンドラインの `--sfnn-l1-lr-mult` などもなくなりました)。
- パッチの 3 ファイル (`bulletou_cuda_backend.cu`、`cuda_cpp/src/lib.rs`、`examples/bulletou.rs`) はどれも衝突なしでマージでき、手で直す所もありませんでした。
  - l1x の追加の入力の重みは、これまでどおり L1 の重みと同じ学習率です。
  - **weight decay は、L1 の重みと同じく `dense_weight_decay` をかけるようにしました** (これまでは、かけていませんでした)。
    L1 の重みだけが縮んで追加の入力の重みが縮まないと、追加の入力の方が相対的に強く効くようになるためです。
    `--sfnn-l1x-weight-decay false` (設定ファイルでは `"sfnn_l1x_weight_decay": false`) で、これまでどおりかけないようにできます。
    `dense_weight_decay` の既定は 0 で、centering (`sfnn_l1_center` など) を使うときは 0 にしかできないので、そのときは結果は変わりません。
    起動時の表示に `SFNN l1x weight decay` の行が出ます。
  - 上の「l1x の重み」の説明から、なくなった `--sfnn-l1-lr-mult` を外しました。

### 確認したこと (GPU のない Linux、Rust 1.97)

衝突なしでマージした 3 ファイルは、本家の変更を逆に戻すと前の版のパッチと 1 バイトも違いませんでした
(そのあと、上の `--sfnn-l1x-weight-decay` を `cuda_cpp/src/lib.rs` と `examples/bulletou.rs` に足しました)。

- `cargo test --lib` は本家 325 件合格 → パッチ 335 件合格で、失敗はありませんでした。
- `examples/bulletou.rs` のテスト (本家 443 件、パッチ 447 件) を 1 件ずつ別のプロセスで走らせると、本家と共通の 443 件は結果がすべて同じでした
  (GPU を使うテストは、GPU がないので本家でもパッチでも同じように失敗します)。パッチの l1x のテスト 4 件は、3 件合格・1 件は既定で無視でした
  (`sfnn_l1x_weight_decay_option` は、既定が on、コマンドラインと設定ファイルの true / false が効くことを確かめます)。
- weight decay の計算そのものは GPU の中なので、GPU のない環境では確かめられていません。
- `sfnn_l1x_export_probe_files` で書き出した 89 個の nn.bin は、前の版のものと 1 バイトも違いませんでした。

## 最新版への移植 (2026-12-12)

やねうら王 master d45e353 に合わせました。BulletOu (666857c) と cshogi (5e9e03d) は前回から変わっていないので、
BulletOu と cshogi のパッチはそのままです。送っていただいたパッチ・スクリプト集は、手元の最新とすべて一致していました。

### やねうら王 (6c366c3 → d45e353)

本家の変更は、詰将棋エンジンの GPS の df-pn (`mate/gps_dfpn/`) の追加とそのための `Position` の関数、
USI の `position startpos` をエンジン側で見分けられるようにする変更 (`Engine::set_position_from_startpos`)、
玉が 1 枚だけの局面の PackedSfen の書き方の修正 (`sfen_packer`)、Makefile のテスト用の設定の追加です。

- パッチと重なるのは `source/Makefile` だけで、衝突なしでマージできました (本家の変更を逆に戻すと前の版のパッチと 1 バイトも違いません)。
  `-l1x` のファイルは本家の変更と重なりません。
- PackedSfen の変更は、玉が 1 枚だけの局面 (詰将棋など) だけです。両玉の局面の書き方は変わらないので、教師局面とスクリプト集には影響しません。

### 確認したこと (GPU のない Linux、clang++ 18.1)

- bench のノード数が本家と一致しました: `_k3k3` 4,692,128 (depth 11)、Sirius (CYF) 948,330 (depth 13)。
  l1x のエディション (値の幅を広げたダミー、depth 9) は SANDYBRIDGE・AVX2 とも 639,273 で、前の版と同じでした。
- 詰将棋エンジン (`YANEURAOU_MATE_ENGINE`) の `go mate` の出力が本家と一致しました。
- `unittest` は 177 / 177 合格 (本家も同じ)。SANDYBRIDGE のビルドに AVX2 / BMI などの命令なし。警告は本家と同じものだけです。

## 最新版への移植 (2026-12-13)

やねうら王 master a76b9f2 と cshogi master 0394687 (1.3.4) に合わせました。BulletOu (666857c) は前回から変わっていないので、
BulletOu のパッチはそのままです。送っていただいたパッチ・スクリプト集は、手元の最新 (DepthLeaf を足した版) とすべて一致していました。

### やねうら王 (d45e353 → a76b9f2)

本家の変更は、GPS の df-pn の履歴つき共有置換表 (`mate/gps_dfpn/`、`Position` の関数、`unittest` のテスト)、
ふかうら王 (dlshogi エンジン) の末端での共有 GPS 詰み探索、詰みのテスト用スクリプト、
通常探索の 3 重延長 (triple extension) の削除 (`yaneuraou-search.cpp`、#365) です。

- パッチと重なるのは `source/engine/yaneuraou-engine/yaneuraou-search.cpp` (`-extra`) だけで、衝突なしでマージできました。
  マージ後のパッチの変更行は、前の版のパッチと 1 行も違いません。`-l1x` のファイルは本家の変更と重なりません。
- 3 重延長の削除で探索が変わるので、同じ depth でもノード数・指し手が前の版と変わります (本家と同じ変化です)。
  Sirius (CYF) で中盤以降の 59 局面を depth 8 で探索すると、ノード数の合計は 4.5% 減りました。
  bench の depth 13 (Sirius) は 948,330 → 286,704 で、延長が重なって爆発していた局面がなくなったためです。

### cshogi (5e9e03d → 0394687)

本家の変更は、玉が 1 枚だけの局面の PackedSfen / HuffmanCodedPos の書き方 (やねうら王 d45e353 と同じ形式) と、
読み書きの範囲の検査 (壊れたデータで例外を出す)、版を 1.3.4 にしたことです。

- パッチと重なるのは `setup.py` の版の行だけで、`1.3.4+native` にしました (ほかはパッチのまま)。`src/common.hpp` は本家が変わっていないのでそのままです。
- 両玉の局面の書き方は変わりません。ランダムな対局の 22,158 局面で、PackedSfen と HuffmanCodedPos が前の版 (1.3.3) と 1 バイトも違いませんでした。
  教師局面とスクリプト集には影響しません。

### 確認したこと (GPU のない Linux、clang++ 18.1、gcc 13)

- bench のノード数が本家と一致しました: `_k3k3` 3,262,869 (depth 11)、Sirius (CYF) 286,704 (depth 13)。
  l1x のエディション (値の幅を広げたダミー、depth 9) は SANDYBRIDGE・AVX2 とも 523,226 でした (3 重延長の削除で前の版の 639,273 から変わりました)。
- `ENABLE_SEARCH_TREE_SAMPLING` 付きのビルドも同じノード数で、`SearchTreeSampleMode=DepthLeaf` は探索の結果を変えずに、1 回の探索につき上限どおりの局面を書き出しました。
- 詰将棋エンジン (`YANEURAOU_MATE_ENGINE`) の `go mate` の出力が本家と一致しました (`tools/tests/mate/data` の 6 局面)。
- `unittest` は 183 / 183 合格 (本家も同じ)。SANDYBRIDGE のビルドに AVX2 / BMI などの命令なし。警告は本家と同じものだけです。
- cshogi: `CSHOGI_MARCH=sandybridge` でビルドし、`test/` のテストが本家と同じ結果になりました
  (`test_nyugyoku.py` の 1 件は本家でも失敗します。Cython 3 では不正な値で ValueError ではなく OverflowError になるためで、パッチとは関係ありません)。


## 最新版への移植 (2026-12-16)

やねうら王 master 178e1ea と BulletOu 9d8908b に合わせました。cshogi (0394687) は前回から変わっていないので、cshogi のパッチはそのままです。
送っていただいたパッチは、前回お渡ししたもの (3 つに分けた版) とすべて一致していました。

### やねうら王 (a76b9f2 → 178e1ea)

本家の主な変更は次のとおりです。

- SFNN2 の名前が SFNNv20 になりました (`SFNN2_...` はビルド時にエラー)。玉の位置の LayerStack `_k8k8` が増えました。
- SFNN (SFNN2 以外) の nn.bin を書き出す関数 (`write_parameters`) が、各層と `sfnn_network.h` から消えました。書き出しは SFNNv20 だけになり、
  `export_net` は埋め込みの評価関数を書き出す形になりました。
- `movepick.cpp`: AVX-512 のない x86 (SSE2 以上) と ARM でも、ベクトル命令の並べ替え (`MoveSorter`、32 手まで) を使うようになりました。
  並べ替えの結果は前と同じです (同じ点数なら元の順のまま)。
- 探索の細かい変更 (前の局面との評価差 `staticEvalDiff`、null move の条件、置換表に当たらなかったときの扱いなど) と、
  GPS の df-pn の並列用の共有テーブル、テストの追加です。

パッチとの関係:

- `-l1x`: `sfnn_network.h` で 1 か所衝突しました。本家が SFNN の書き出しを消したので、l1x の重みの書き出し
  (`write_l1x_parameters` / `write_l1x_block`) も消しました。読み込みは変わりません。
  (やねうら王で SFNN の nn.bin を書き出すことはありません。l1x の nn.bin は BulletOu が書き出します)
  ほかの 6 ファイルは衝突なしでマージでき、パッチの変更行は前の版と同じです。`_k8k8` と l1x の接尾辞は一緒に使えます
  (`nnue_arch_gen.py` で `SFNN_halfka2_1024_7_64_k8k8_l1decl_l1hand` などを確かめました)。
- `-SearchTreeSample`: 衝突なしでマージでき、パッチの変更行は前の版と同じです。
- `-extra`: 3 ファイルで衝突しました。どれも本家が消した書き出し関数の隣にパッチのコードがあったためで、
  本家に合わせて書き出し関数を消し、パッチのコードは残しました (`affine_transform_sparse_input.h` の `init_group_size()`、
  `cyf_feature_transformer.h` の `sse_product()`)。`movepick.cpp` は `#include` の行だけです。
  ほかのファイルを含め、パッチの変更行は前の版と同じです。
- 本家の新しい並べ替えと、パッチの Lazy quiet sort (quiet の手を必要な分だけ heap から取り出す) を比べました。
  `_k3k3` の bench (depth 11、4 回の平均、SANDYBRIDGE) で、パッチのまま 645,014 NPS、Lazy をやめて本家の並べ替えだけにすると 581,601 NPS
  (−9.8%) でした。32 手以下を本家の並べ替えにする版も 637,048 NPS で速くならなかったので、パッチは前のままです。
  ノード数はどれも同じです (返す指し手の順は変わりません)。

### BulletOu (666857c → 9d8908b)

本家の主な変更は、`_k8k8`、SFNN2 の名前を SFNNv20 に (前の名前も読めます)、SFNN2 の epoch ごとの `warmup` と `sfnn_qat`、
玉が 1 枚の局面で LayerStack の玉の升を反転するときの修正、`.pack` の平手 (start_flag 1) の初期局面の飛車と角の入れ替わりの修正です。

- `.pack` の平手の修正は、パッチで前から直していたものと同じ内容です。本家が直したので、
  `crates/bulletou_lib/src/value/loader/shogipack.rs` はパッチから外しました (本家のものを使います)。
- `examples/bulletou.rs` で 1 か所衝突しました (設定ファイルの true/false を引数に直す一覧)。本家の `--sfnn-qat` と
  パッチの `--sfnn-l1x-weight-decay` の両方を入れました。
- gen2 の設定ファイル (SFNN) の学習で使う部分には、本家の変更はありません (変更は SFNN2・`_k8k8`・玉が 1 枚の局面だけです)。

### 確認したこと (GPU のない Linux、clang++ 18.1)

- bench のノード数が本家と一致しました: `_k3k3` 2,443,968 (depth 11)、Sirius (CYF) 401,397 (depth 13)。
  l1x のエディション (値の幅を広げたダミー、depth 9) は 697,303 で、`-l1x` だけ・`-l1x` + `-SearchTreeSample`・3 つすべて、
  SANDYBRIDGE・AVX2、`ENABLE_SEARCH_TREE_SAMPLING` の有無でどれも同じでした (本家の探索の変更で前の版の 523,226 から変わりました)。
- `-l1x` → `-SearchTreeSample` だけのビルドと 3 つを当てたビルドで、`DepthLeaf` の全候補 (上限 0) で書き出したファイルが
  1 バイトも違いませんでした (絞り込みなし 4,338 局面、MaxStatic 3000 + Quiet 3,141 局面)。
- 詰将棋エンジン (`YANEURAOU_MATE_ENGINE`) の `go mate` の出力が本家と一致しました (`tools/tests/mate/data` の 31 局面)。
- `unittest` は 184 / 184 合格 (本家も同じ)。SANDYBRIDGE のビルドに AVX2 / BMI などの命令なし。警告は本家と同じものだけです。
- BulletOu: ライブラリのテスト 335 件合格。`bulletou` のテストは 401 件合格 (前の版 395 件)。失敗 5 件・中断 4 件は前の版と同じもので、
  GPU が必要なもの (このテスト環境では中断) と、本家のテストの期待値が古いものです。
  `sfnn_l1x_export_probe_files` で書き出した 89 個の nn.bin が、前の版 (666857c + パッチ) のものと 1 バイトも違いませんでした。

## 最新版への移植 (2026-12-16、846b943)

やねうら王 master 846b943 に合わせました。BulletOu (9d8908b) と cshogi (0394687) は前回から変わっていないので、そのままです
(送っていただいた zip の中身が、前回の本家と 1 バイトも違わないことを確かめました)。
パッチは前回お渡ししたもの (`-l1x` (`_l1neg` を含む)・`-SearchTreeSample`・`-extra`・BulletOu・cshogi) を元にしています。

### やねうら王 (178e1ea → 846b943)

本家の変更は 20 ファイルで、どれも詰将棋の GPS df-pn (`source/mate/gps_dfpn/`) とそのテスト (`source/testcmd/position_test.cpp`) です。
攻め方の局面の子の一覧 (`AttackNode` の children) を、構造体の配列から項目ごとの配列 (`AttackChildren`) に組み替えたものが中心です。
3 つのパッチはどれもこの 20 ファイルに触れていないので、衝突はなく、パッチのファイルは前回とまったく同じです。

### 確認したこと (GPU のない Linux、clang++ 18.1)

- 本家 + 3 つのパッチのファイルを重ねた木が、こちらでマージした木と一致しました。
- bench のノード数が本家と一致しました: `_k3k3` 2,443,968 (depth 11)、Sirius (CYF) 401,397 (depth 13)。
  l1x のエディション (depth 9) は 697,303 (`ENABLE_SEARCH_TREE_SAMPLING` 付きも同じ)、
  `_l1neg` + l1x のエディション (ダミー) は 158,903 で、`-l1x` だけのビルドと 3 つすべてのビルドで同じです。どれも前回と同じ値です。
- `_l1neg` の整数の推論 (`SFNN_halfka2_1024_7_64_l1neg`) と `_l1neg` なし (`SFNN_halfka2_1024_7_64`) が、Python の計算と 25/25 一致しました。
- 詰将棋エンジン (`YANEURAOU_MATE_ENGINE`) の `go mate` の出力が本家と一致しました (`tools/tests/mate/data` の 31 局面)。
- `unittest` は 184 / 184 合格 (本家も同じ)。SANDYBRIDGE のビルドに AVX2 / BMI などの命令なし。警告は本家と同じものだけです。

## 最新版への移植 (2026-12-19、fc21c8e)

BulletOu shogi-support fc21c8e・やねうら王 master 78b7d6e に合わせました (やねうら王側の記録は、やねうら王パッチの
`L1X_README.md` の「最新版への移植 (2026-12-19、78b7d6e)」の節にあります)。cshogi (0394687) は前回から変わっていません。

### BulletOu (9d8908b → fc21c8e)

本家の変更は、エポックごとに教師ファイルを切り替える設定 (`"teacher": {"epoch1": "a.psv", "epoch3": "b.psv"}`) です。
`examples/bulletou.rs` (設定の読み込みと再開のときの教師の判定) と `examples/sfnn2_reference_train.rs`
(教師が変わるところで読み込みを 0 から始め直す) が変わり、ドキュメント・`scripts/grid_search.py` とそのテストも変わりました。
**本家の判定により、この設定は SFNNv20 (`SFNN2_...`) だけで使えます。SFNN (`SFNN_halfka2_...` など) ではエラーになります。**

パッチと重なるのは `examples/bulletou.rs` だけで、3-way マージで衝突なく入りました (パッチの変更 1,081 行はそのままです)。
`sfnn2_reference_train.rs` などはパッチが触っていないので、本家のままです。

### 確認したこと (GPU のない Linux、Rust 1.97、CUDA はダミー)

- `cargo check` (ライブラリ・examples・テスト、`bulletou-cuda-cpp` のすべてのターゲット): エラーなし。
  警告 4 件は本家のコード (`#[arg(skip = 1.0)]`) のもので、パッチのコードの警告はありません。
- ライブラリのテスト 336 件合格 (前回と同じ)。`bulletou` のテストは 402 件合格・45 件 ignored (本家が足したテスト 1 件は GPU が必要で ignored)、
  失敗 5 件・中断 4 件は前回とまったく同じもの (GPU やダミーの CUDA の都合のもの) です。
- `sfnn_l1x_export_probe_files` の 89 個の nn.bin が、前回と 1 バイトも違いませんでした (書き出しの形式は変わっていません)。

## 最新版への移植 (2026-12-23、ad04cb0)

BulletOu shogi-support ad04cb0・やねうら王 master 6a8dc2b に合わせました (やねうら王側の記録は、やねうら王パッチの
`L1X_README.md` の「最新版への移植 (2026-12-23、6a8dc2b)」の節にあります)。cshogi (0394687) は前回から変わっていません。

### BulletOu (5fc250e → ad04cb0)

本家の変更は、**SFNNv20 (`SFNN2_...`) の CYF 入力 (`halfkahm2_cyf`) の高速化**と、玉の位置のバケット k4k4 です。

- 局面ごとの入力の数が少ないバッチを詰めて作り (`compact_sparse`)、GPU へは 24 bit に詰めて送る (`PackedSparse24`)。
  詰めた形に入りきらないバッチは、従来の形で作り直します。
- Threat を 512 幅で持つ FT の CUDA カーネルと checkpoint (`sfnn2_threat.*`・`sfnn2_packed_checkpoint.rs` など)。
- **どれも SFNNv20 の CYF 入力だけ**で、SFNN (お使いの `SFNN_halfka2_...`) の学習は変わりません
  (`compact_sparse` は入力の名前が `halfkahm2_cyf` のときだけ働きます)。

パッチと重なったのは 3 ファイルで、ほかに 1 ファイルを直しました。

- `teacher_batch.rs`: 1 か所で衝突しました。本家の「詰めた形に入りきらなければ作り直す・行を詰める」処理の後に、
  パッチの l1x のビット列の受け渡しを置きました (作り直すときは、同じ関数を呼び直すので l1x もそこで作られます)。
  また、本家が足したテスト `sparse24_reused_buffers_preserve_varying_batch_sizes` が `FastBatchHost` を項目ごとに書いて作るので、
  パッチが足した項目 `l1x_bits: None` を足しました。
- `bulletou_cuda_backend.cu`・`examples/bulletou.rs`: 3-way マージで衝突なし。
- **`examples/sfnn2_reference_train.rs` (今回からパッチのファイル)**: 本家の新しいコードが `FastBatchHost` を項目ごとに書いて作るので、
  `l1x_bits: None` を足しました (足さないとテストのビルドが通りません)。

### 確認したこと (GPU のない Linux、Rust 1.97、CUDA はダミー)

- `cargo check` (すべてのターゲット): エラーなし。警告 4 件は前回と同じ本家のコードのものです。
- ライブラリのテスト 361 件合格 (本家が 7 件増やしました。`compact_cyf_batch_matches_full_and_retries_overflow` や
  `sparse24_*` も合格)。
- `bulletou` のテストは 404 件合格・50 件 ignored (本家が足したテスト 4 件のうち 2 件は合格、2 件は GPU か本物のデータが必要で ignored)。
  失敗 5 件・中断 4 件は前回とまったく同じもの (GPU やダミーの CUDA の都合のもの) です。
- `sfnn_l1x_export_probe_files` の 89 個の nn.bin が、前回と 1 バイトも違いませんでした。

## 最新版への移植 (2026-12-20、5fc250e)

BulletOu shogi-support 5fc250e に合わせました。やねうら王 (78b7d6e) と cshogi (0394687) は前回から変わっていないので、
やねうら王パッチ・cshogi パッチはそのままです。

### BulletOu (fc21c8e → 5fc250e)

本家の変更は 2 つです。

- **すべて 0 の教師レコードを無視する** (`crates/bulletou_lib/src/value/teacher_batch.rs`)。
  40 バイトすべて 0 の PackedSfenValue (玉の升も 0 なので局面として読めない) は、損失の重みを 0 にして学習に使わず、
  読み出し位置 (再開の位置) はそのまま進めます。あったバッチでは `WARN: ignored N all-zero teacher records in this batch` と表示します。
  SFNN (お使いの `SFNN_halfka2_...`) の学習にも効きます。
- SFNNv20 の ThreatFull を FT の一部の幅だけに入れる設定 (`sfnn_threat_width`、`sfnn_threat_factorizer`) と、
  そのための CUDA カーネル・checkpoint (`sfnn2_threat.*`、`sfnn2_packed_checkpoint.rs` など)。**SFNNv20 専用**で、SFNN ではエラーになります。

パッチと重なったのは 4 ファイルです。

- `teacher_batch.rs`: 2 か所で衝突したので手で直しました。どちらも両方の変更を残すだけで済みました
  (l1x のビット列の準備と本家の 0 レコードの数え方が同じ場所に、バッチの最後の l1x の受け渡しと本家の WARN の表示が同じ場所にあったため)。
  本家の「すべて 0 なら飛ばす」処理は、局面ごとのループの先頭 (`decode()` の前) にあり、パッチの l1x のビット列を作る処理より前で `continue` します。
  そのため、飛ばしたレコードの l1x のビットは 0 のままで、読めない局面を `decode()` することもありません。
- `bulletou_cuda_backend.cu`・`cuda_cpp/src/lib.rs`・`examples/bulletou.rs`: 3-way マージで衝突なしでした (本家の追加は数行ずつ)。

### 確認したこと (GPU のない Linux、Rust 1.97、CUDA はダミー)

- `cargo check` (ライブラリ・examples・テスト、`bulletou-cuda-cpp` のすべてのターゲット): エラーなし。警告 4 件は前回と同じ本家のコードのものです。
- ライブラリのテスト 354 件合格 (本家が 18 件増やしました。0 レコードのテスト `zero_psv_records_keep_source_cursor_and_do_not_contribute` も合格)。
- `bulletou` のテストは 402 件合格・48 件 ignored (本家が足したテスト 3 件は GPU が必要で ignored)。
  失敗 5 件・中断 4 件は前回とまったく同じもの (GPU やダミーの CUDA の都合のもの) です。
- `sfnn_l1x_export_probe_files` の 89 個の nn.bin が、前回と 1 バイトも違いませんでした (書き出しの形式は変わっていません)。

## L1 の出力の活性化 `_l1neg` の追加 (2026-12-16)

アーキテクチャ名に `_l1neg` を付けると、fc_0 (L1) の出力 x の活性化に、負の側の ClippedReLU `clamp(-x, 0, 1)` を足します。

| | fc_1 (L2) の入力 | 個数 (H1 = 7) |
|---|---|---|
| これまで | `[SqrClippedReLU(x) , ClippedReLU(x)]` | 14 |
| `_l1neg` | `[SqrClippedReLU(x) , ClippedReLU(x) , ClippedReLU(-x)]` | 21 |

    SFNN_halfka2_1024_7_64_l1neg
    SFNN_halfka2_1024_7_64_l1neg_l1decl_l1kingpos_l1hand_l1progress8
    SFNN_halfka2_1024_15_64_k3k3_progress8_l1neg

- SqrClippedReLU は `min(x², 1)` なので負の x も通しますが、符号は分かりません。`_l1neg` で負の側にも一次の項 (符号つきの値) が入ります。
  (ショートカット (H1 = 8n−1 の最後の出力) はこれまでどおり活性化なしで出力に足します)
- l1x (`_l1decl` など) と一緒に使えます。どの順で書いてもかまいません。BulletOu が出力する名前は `_l1neg` を l1x の前に置きます。
  SFNN だけです (SFNNv20 と NNUE ではエラー)。CYF / FT8 の名前にも付けられます。
- 計算量: fc_1 は入力を 32 個単位で計算するので、H1 = 7 (21 個) と H1 = 8 (24 個) では変わりません。
  H1 = 15 (45 個) では fc_1 の入力が 32 → 64 になります (1 局面の評価全体から見ればごくわずかです)。
- 前の nn.bin・checkpoint とは形が違うので、`_l1neg` は最初から学習してください。

### nn.bin の形式

- 各 LayerStack の network hash を `0x7E6A1D35` で xor します (l1x の xor と重ねます)。`_l1neg` のない nn.bin をやねうら王で読むと
  "nn.bin hash mismatch" の警告が出ます (l1x と同じ扱いです)。
- fc_1 の重みは 1 行が `3 × H1` 個 (32 の倍数に 0 で埋める) で、列の順は `[square , linear , negative]` です。
- 負の側の整数の計算は `clamp((-x) >> 6, 0, 127)` です (x は fc_0 の出力。正の側の `clamp(x >> 6, 0, 127)` を x → −x にしたもの)。
- 説明の文字列の最後に `;L1Neg=1` を付けます (やねうら王は見ません。CYF はアーキテクチャ名に `_L1NEG` が入ります)。

### やねうら王 (`-l1x` と `-extra`)

- `sfnn_network.h`: `L1xSpec` の bit 16 を `_l1neg` にしました (入力ではないので l1x の入力数には数えません)。
  fc_1 の入力数を `kL2InDims` (`kHidden1Dims × 2` か `× 3`) にし、`make_hidden1_input()` と AVX-512 の
  `make_hidden1_input_packed()` に負の側を足しました。`-extra` の `sfnn_network.h` にも同じ変更を入れました。
- `tools/build/nnue_arch_gen.py`: `_l1neg` を読んで `kL1xSpec` の bit 16 と `NNUE_SFNN_L1NEG` を出します。
- `tools/build/nnue_dummy_gen.py`: `_l1neg` のダミーの nn.bin を作れるようにしました。

### BulletOu

- `--arch` の `_l1neg`。形 (`SfnnForwardShape::l1_neg`) と CUDA のコンテキストに持たせ、L2 の入力の幅を「L1 の 2 倍」と決め打ちしていた箇所を
  すべて `l2_in` (`2 × H1` か `3 × H1`) にしました。
- 学習: 順伝播・逆伝播 (負の側の勾配は −1)、dense QAT (整数の負の側と、境目の扱い)、L1 の BatchNorm (`_l1neg` では
  枝の計算を BN と一緒にせず、BN の後に普通に計算します)、L2 の Glorot 初期化の fan_in、
  L1 revive (3 本の枝の平均で L2 の bias を補正。負の側で飽和した unit も「定数の unit」に数えます)、L2 revive、
  recycle の実験 (3 本の枝を bias にたたむ)。
- 書き出しと読み込み: nn.bin (network hash の xor)、nn16 (`export-nn16`)、`quantized-test` と FT8 の厳密な検証 (CPU / GPU)、
  `nerf`、`calibrate-nn-bin` (l3 bias の位置)。
- 検証の統計 (`l1` / `l1_square` の飽和率、unit ごとの飽和数) は、これまでどおり正の側と二乗の枝だけを数えます (負の側の飽和は数えません)。
- テストを 3 つ足しました: アーキテクチャ名の読み書き、CPU の参照実装 (`fast_sfnn.rs`) の負の側、L1 revive の 3 本の枝。
  `sfnn_l1neg_export_probe_files` (`#[ignore]`) は、乱数の重みの nn.bin と CPU の整数推論の結果を書き出します (やねうら王との比較用)。

### 確認したこと (GPU のない Linux、clang++ 18.1、Rust 1.97)

- やねうら王の整数推論: FT を 0 にした nn.bin (fc_0 の出力 = fc_0 の bias) に乱数の重みを入れて、Python で計算した評価値と `eval` を比べました。
  `_l1neg` の 7_64 (SANDYBRIDGE・AVX-512 VNNI)、8_32 (SSE の `propagate_pair`)、15_64 (AVX2・AVX-512 VNNI) で 25 / 25、
  `_l1neg` なしの 7_64 も 20 / 20 一致しました (0 付近と飽和の境目の値も混ぜています)。
- BulletOu ↔ やねうら王: `sfnn_l1neg_export_probe_files` の nn.bin (乱数の重み) で、BulletOu の CPU の整数推論 (`quantized-test` と同じ関数) と
  やねうら王の `eval` が 300 局面すべてで一致しました (`_l1neg` あり・なし、SANDYBRIDGE・AVX-512 VNNI)。
- `_l1neg` のダミーの nn.bin で、ユーザーのエディション (`..._l1neg_l1decl_l1kingpos_l1hand_l1progress8`) の bench (depth 9) のノード数が
  SSE2・SANDYBRIDGE・AVX2・AVX-512 VNNI ですべて 158,903 で、`-l1x` だけと 3 つすべてのビルドでも同じでした。
- `_l1neg` を付けないエディションは前の版と変わりません (bench 697,303、depth 9)。BulletOu の `sfnn_l1x_export_probe_files` の
  89 個の nn.bin も前の版と 1 バイトも違いませんでした。
- BulletOu のテスト: ライブラリ 336 件合格 (1 件追加)。`bulletou` のテストは 402 件合格 (1 件追加)、失敗 5 件・中断 4 件は前の版と同じものです。
  `bulletou-cuda-cpp` は GPU のいらないテストが合格し、GPU のいるものはこの環境では中断します (前の版と同じ)。
- CUDA のコード (`bulletou_cuda_backend.cu`) は、この環境に GPU も nvcc もないので動かしていません。
  clang++ の CUDA (CUDA 12.9 のヘッダー、sm_61) で host 側と device 側 (PTX) のコンパイルが通ることを確かめました。
  **GPU での最初の学習のときは、少し学習してから `quantized-test` (CPU) と学習中の quantized validation (GPU) の値がそろうかを見てください。**
