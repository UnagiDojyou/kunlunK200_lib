# KunlunK200 single-PD prefill W8 最適化の統合レビュー

> 対象コミット SHA: `1ae74afd6662a266fdec3674da364dac9d5cf9e4`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-20。worktree `k200-pp1pd-1500-lib` の未コミット差分 (`72a4519` 基点) を確認し、`main` に統合した。検証ログは `results/k200-pp1pd-1500-verify-20261220.tGWu0a/` に保存した。

> 2026-12-20 追記: 項目 4, 5, 7 は `docs/pp1pd-1500-fix-report.ja.md` で対応した。項目 1, 2, 3, 6, 8, 9, 10 は未対応。

## 変更概要

- Common Q4 に **PP W8** レイアウトを追加 (対象: K=4096/N=4096, K=4096/N=11008, K=11008/N=4096)。各 Q4 行を rowwise INT8 に量子化し、`N * k_pad` バイト (K=11008 は 11136 にパディング) を確保する。既定で有効 (`KUNLUN_PP_W8=1`)。
- Q/K 重みは `upload(..., neox_rope_perm=true)` で NeoX 用に行を並べ替える。`pp_w8_ready()`, `pp_w8_neox()`, `pp_w8_k_tile()`, `pp_w8_k_pad()` を追加。
- 新しい単一PD prefill 融合 API: `PPPrefillWorkspace`, `PPPrefillLayerSpec`, `PPPrefillRunSpec`, `pp_prefill_execute()`。融合カーネル 10 本 (`kunlun-w8-pp-gemm`, `kunlun-w8-pp-gu-swiglu`, `kunlun-pp-rms-quant`, `kunlun-pp-rope-kv*`, `kunlun-pp-kv-unpack`, `kunlun-pp-causal-mask`, `kunlun-pp-attn-out-quant`, `kunlun-pp-chunk-softmax`, `kunlun-pp-flash-attn`) を追加。
- FlashAttention 用の永続 FP16 KV シャドウ 256 MB (32 layers x 512 tokens x 32 heads x 128 dims) を `KUNLUN_PP_FA` で有効化 (既定 ON)。`KUNLUN_PP_FA=0` で非永続経路。
- PP W8 重みは `common_q4_matmul()` の汎用フォールバック (`pp_w8_matmul_single()`) でも使われる。新しい環境変数: `KUNLUN_PP_W8`, `KUNLUN_PP_FA`, `KUNLUN_PP_M512`, `KUNLUN_PP_STEP_PROFILE` (ほか llama.cpp 側の `KUNLUN_PP_FAST`, `KUNLUN_PP_DEBUG`)。

## 動作確認とベンチマーク

### 単一PD 7B Q4_0 (llama-bench, r=3, モデルロード除く)

| 条件 | PP512 | TG128 | PG512+128 |
| --- | ---: | ---: | ---: |
| 既定 (PP W8 + PP fusion), ub512 | **3359.6** | **13.68** | **63.09** |
| `KUNLUN_PP_FAST=0` (PP W8 のまま), ub512 | 599.1 | - | - |
| `KUNLUN_PP_W8=0` (従来), ub512 | 416.1 | 45.43 | - |
| ub128 / ub256 / ub512 (PP のみ) | 1987.0 / 2852.4 / 3358.9 | - | - |
| 2PD Tensor Split, ub128 | 419.8 | 51.96 | 164.56 |

- prefill は **8.1 倍** (416 -> 3359 tok/s) になり、目標 1500 を大きく上回る。fusion 無効の PP W8 でも 599 tok/s。
- ただし **TG は 45.50 -> 13.68 tok/s (3.3 倍低下)**、PG は 190.3 -> 63.1 tok/s。PP W8 では `CommonQ4Weight::v7_ready()` が false になり、単一PD M=1 融合経路が `QKV/WO V7 weight` で decline して汎用 `pp_w8_matmul_single` に落ちるため。
- Tensor Split は分割形状が PP W8 対象外となるため、従来と同等。
- 最高温度 63 C、`THERMAL_ABORT` なし。

### HBM 使用量 (`xpu_smi` ピーク)

| 条件 | HBM | L3 |
| --- | ---: | ---: |
| 既定, ub512 (PP/TG/PG) | **7985 / 8064 MB** | 14 MB |
| 既定, ub128 / ub256 (PP のみ) | 7765 / 7787 MB | 14 MB |
| `KUNLUN_PP_FA=0`, ctx512 smoke | 7642 MB | 14 MB |
| `KUNLUN_PP_W8=0`, PP / TG | 4875 / 5178 MB | 12 / 2 MB |

- 既定は HBM がほぼ満杯。ctx 1024 の teacher-forced smoke では、最終 lm_head 用 Q6 W8 フルパック (125 MB) の確保で失敗した (失敗前 7963 MB)。`KUNLUN_PP_FA=0` にすると 256 MB 減り、ctx 1024 でも完走した。
- L3 は 14 MB を要求し、確保できない場合は `require` で中断する (HBM フォールバックなし)。

### 数値検証

- 長いプロンプト (26 tokens, ctx512, FA on) の teacher-forced logits (33 位置):
  - 既定 PP fusion: NMSE **0.004904**, mean KL **0.003636**, max KL 0.015945, greedy 33/33 一致。
  - `KUNLUN_PP_FAST=0`: NMSE 0.005469, mean KL 0.004802, 33/33 一致。fusion との差は mean KL 0.003306。
  - `KUNLUN_PP_W8=0`: NMSE 0.002654, mean KL 0.001640, 33/33 一致。
- `examples/kunlun/verify.sh` (ctx256, batch/ubatch 8, M=6 のため PP fusion は不発):
  - single / layer: NMSE 0.003143, mean KL 0.007881 (従来 0.000230 / 0.000755)。row: NMSE 0.000211, mean KL 0.000622 で従来同等 (row は PP W8 対象外)。
  - スクリプト全体は rc=0。ただし `test-backend-ops` が未ビルドだったため、ビルド設定を `LLAMA_BUILD_TESTS=ON` にして実行した。
- ライブラリ標準検証 `tools/verify.sh`: 30/30 PASS。`k200-p100-bounds-test`、`k200-swiglu-contract`: PASS。
- **既存テストの失敗**: `k200-q4-defaults-test` は既定で `Q4_DEFAULTS_FAIL` (`KUNLUN_PP_W8=0` で PASS)。`k200-common-q4-bench 4096x4096 M=1 f32` は `VALIDATION impl=1.38e-4 limit=1e-10 components=0` で失敗 (`KUNLUN_PP_W8=0` では PASS)。PP W8 経路が MAC 統計と診断ビューを更新しないため。

## コード上の問題点

### 1. 高: 既定の PP W8 が単一PD M=1 decode を大きく退行させる

`pp_w8_ready` の重みは `v7_ready` が false になるため、既存の `single_m1_compile()` の `m1_v7_weight_ready()` 条件を満たさず、decode は汎用 `pp_w8_matmul_single()` に落ちる。実測 TG 45.50 -> 13.68 tok/s、PG 190.3 -> 63.1 (ub512)。PP 最適化の既定 ON が decode 性能を 3.3 倍悪化させる。`KUNLUN_PP_W8=0` で元に戻る。prefill 専用にゲートするか、decode 用の重み/経路を別に保持する必要がある。

### 2. 高: HBM が飽和し、ctx 1024 で失敗する

既定の PP W8 は対象重みの保存量を約 3 GB 増やす (HBM 4875 -> 7985 MB)。ctx 1024 の smoke では Q6 lm_head の W8 フルパック 125 MB を確保できず `require(ptr_)` で失敗した。`KUNLUN_PP_FA=0` で 256 MB 減らすと ctx 1024 は完走する。既定の永続 KV シャドウ (256 MB) と L3 14 MB 固定も含め、メモリ設計の見直しが必要。

### 3. 高: pos/kv_slot の D2H コピー後に wait/check がない

`ggml/src/ggml-kunlun/single-pp-prefill.inc` の 317, 326, 332 行で `kunlun::copy(..., device_to_host)` の戻り値を無視し、`kunlun::wait()` も呼ばずにホスト配列を読む。`kunlun::copy()` は `xpu_memcpy` を呼ぶだけで待機しないため、pos0 や kv_slot の検証がレースになる。`check(copy(...)); check(xpu_wait());` が必要。

### 4. 高: PP ワークスペースのリソース解放漏れ

`PPPrefillWorkspace::Impl::~Impl()` は永続 KV と vendor コンテキストだけを解放し、メンバの `Kernel::Impl k_*` が保持するカーネルコードを `xpu_free` しない (`m1-decode.inc` の `Impl` は全カーネルを解放している)。また `~PPPrefillWorkspace()` は `delete impl_` を呼ぶだけで device 選択/wait をしない。`pp_fallback_ws[2]` はプロセス終了まで残るグローバル workspace で、PP 未使用時も `init()` されるとメモリを保持する。`init()` は device 変更時に永続シャドウやカーネルを再初期化せず、`persist_tried` もリセットしない。

### 5. 中: PP W8 が既存の診断・テスト・別経路と整合しない

- `pp_w8_matmul_single()` は `common_q4_matmul()` から呼ばれるが、`last_values` / `last_scales` を設定しない (components=0)。`k200-common-q4-bench` の実装検証と `k200-q4-defaults-test` の MAC 統計検証が既定で失敗する。テスト側の対応か診断ビューの追加が必要。
- `common_q4_matmul_pair()` は `v7_ready` だけを拒否し、`pp_w8_ready` を検査しない。条件が一致すると pair カーネルが PP W8 ストレージを Micro32Bank として読む可能性がある。今回の単一PD M=6/layer テストでは大きな崩れは出なかったが、ガード不足。
- `common_q4_get_rows()` / `_async()` も PP W8 を legacy レイアウトとして扱う。7B 埋め込み (N=32000) は対象外だが、公開 API/他形状では誤読の可能性。
- `common_q4_size()` / `CommonQ4Info.payload_bytes` が PP W8 のバイト数に変わるが、ABI 文書・DEFAULTS・README は未更新。新 API/環境変数 (`KUNLUN_PP_W8`, `KUNLUN_PP_FA`, `KUNLUN_PP_M512`, `KUNLUN_PP_STEP_PROFILE`) も未記載。

### 6. 中: NeoX 並べ替えがプロセス全体に影響する

llama.cpp の `pp_w8_neox_active[2]` は Q/K 重み (4096x4096) をアップロードした時点で true になり、解除されない。以降、同一デバイスの全 ROPE (mode=0, head dim=128) が mode=2 に変わる。`neox_rope_perm` はテンソル名と形状だけで決まり、モデル種別/コンテキスト/PP 経路の利用可否では判定しない。複数モデルを同一プロセスで扱う場合、別モデルの RoPE を誤って変更する危険がある。コンテキスト単位のフラグか、重みの並べ替えと RoPE モードをモデル単位で管理すべき。

### 7. 中: バージョン/ABI

`CommonQ4Weight::upload` のシグネチャが `upload(const void*, size_t, bool = false)` に変わり、マングル名が変わる。`PPPrefillWorkspace` など新しい公開 API も追加されたが、ライブラリのバージョンは 0.7.16 のまま。古い 0.7.16 を system library として使う llama.cpp ビルドは `find_package(0.7.16)` を通過してもリンクできない。バージョン更新と ABI/API 文書の追加が必要。

### 8. 中: 適用範囲とフォールバック

PP W8 は `pp_w8_eligible()` の形状だけで選ばれ、単一PD 7B の PP 高速経路を使わないモード (decode、M<16、layer split など) でも保存形式が変わる。`KUNLUN_PP_FAST=0` でも PP W8 のレイアウトは残る。L3 14 MB を確保できない場合や HBM 不足の場合に HBM フォールバックせず中断する。単一PD/7B/M>=16/FA などの条件に限定するか、ロールバックと警告を用意すべき。

### 9. 中: 永続 KV シャドウの妥当性

`persist_valid_end[l]` とキャッシュポインタだけで再利用を判定し、KV の世代/内容や状態復元・clear・context shift を追跡しない。同じ位置への状態復元や別シーケンスで古いシャドウを使う可能性がある。`KUNLUN_PP_FA=0` では非永続経路になり、ctx512 の logits は同一だった。

### 10. 低: 性能・その他

- `single_pp_try_execute()` はグラフごとに毎回プランを再コンパイルし、pos/kv_slot のホスト検証も毎回行う。M が小さい場合のオーバーヘッドになり得る。
- `pp_prefill_execute()` はチャンクごとにホストで cos/sin 表を再計算する。
- 永続シャドウは 32 layers / 512 tokens 固定で、それ以外は非永続に落ちる。
- 既存の `q4-defaults-test` / `common-q4-bench` は PP W8 既定に未追従。
