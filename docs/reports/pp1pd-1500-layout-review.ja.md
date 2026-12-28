# 1PD prefill/decode レイアウト統一と PP W4 の統合レビュー

> 対象コミット SHA: `0746cbe32082f9ef762154817887af8efdabe6bb`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-21。worktree `k200-pp1pd-1500-lib` の未コミット差分 (`1ae74af` 基点) を確認し、`main` に統合した。検証ログは `results/k200-pp1pd-layout-20261221.hOy1pp/` に保存した。

> 2026-12-21 追記: 後続修正で既定を V7 統一 (`KUNLUN_PP_W4=0`, `KUNLUN_PP_W8=0`) にし、項目 2, 4, 8 を修正した。詳細は `docs/pp1pd-1500-layout-fix-report.ja.md`。

## 変更概要

- PP prefill が V7 wave60 重みを直接受け取り、必要な層・射影だけをオンデマンドで PPW8 レイアウトへ変換する経路を追加 (`kunlun-v7-wave60-dequant-ppw8`)。
- Q/K の RoPE 順を prefill 中だけ NeoX へ変換し、K cache を decode 側の通常順へ戻す (`kunlun-pp-deinterleave-qk`, `kunlun-pp-neox-to-norm-f16`)。これにより V7 重みの decode M=1 経路と同じ KV/RoPE 順を使える。
- PP W4 レイアウトを追加。`KUNLUN_PP_W4=1` (既定) と tensor 名ベースのヒューリスティックで対象を選び、rowwise W4 へ再量子化する。`KUNLUN_PP_W4_MODE`, `KUNLUN_PP_W4_PROJS`, `KUNLUN_PP_W4_MIN_L/MAX_L`, `KUNLUN_PP_W4_MAX_NMSE`, `KUNLUN_PP_W4_FFN_ONLY` で制御する。行列ごとの NMSE が上限を超えると W8 の別バッファへフォールバックする。
- 新しい公開 API: `common_q4_size(k,n,tensor_name)`, `CommonQ4Weight(...,tensor_name)`, `pp_w4_ready()`, `pp_weight_data()`。llama.cpp は tensor 名を渡して W4 対象を選ぶ。
- 新しいカーネル: `kunlun-w4-pp-gemm`, `kunlun-w4-pp-gu-swiglu`, `kunlun-v7-wave60-dequant-ppw8`, `kunlun-pp-deinterleave-qk`, `kunlun-pp-neox-to-norm-f16`。

## ベンチマーク

### single-PD 7B Q4_0, llama-bench, ub512, r=3

| 設定 | PP512 | TG128 | PG512+128 | HBM ピーク |
| --- | ---: | ---: | ---: | ---: |
| 既定 (PP W4 smart + PP W8) | 3379.6 | 14.51 | 66.28 | 6448 MB |
| `KUNLUN_PP_W4=0 KUNLUN_PP_W8=0` (V7 統一) | 1189.3 | 45.36 | 189.79 | 6407 MB |
| `KUNLUN_PP_W4=0` (PP W8 のみ), PPL 時 | - | - | - | 8052 MB (OOM) |

- 既定の PP のみ: ub128 2062.1、ub256 2835.3 tok/s。V7 統一の PP のみ: ub128 384.1、ub256 704.0 tok/s。
- 既定は PP W4/W8 の重みレイアウトを使うため、単一PD M=1 融合 decode 経路が V7 条件を満たさず decline する。V7 統一設定では M=1 融合経路が compile され、TG 45.36 tok/s に戻る。
- 既定の ctx1024 teacher-forced smoke は完走 (HBM 6554 MB)。前回の PP W8 既定で発生していた Q6 W8 フルパック確保失敗は、W4 により既定では解消している。

### 精度と PPL

- 長いプロンプト (26 tokens, ctx512, teacher-forced, CPU 基準):
  - 既定 W4/W8: NMSE **0.034882**, mean KL **0.018811**, max KL 0.091657, greedy 33/33 一致。
  - V7 統一: NMSE **0.004084**, mean KL **0.003580**, max KL 0.023902, greedy 33/33 一致。
  - 前回の PP W8 既定: NMSE 0.004904, mean KL 0.003636。
- `examples/kunlun/verify.sh`:
  - 既定: model-none の logits 検証で **NMSE 0.012538** / mean KL 0.020865 となり失敗 (rc=1)。
  - V7 統一: rc=0、single/layer NMSE 0.000230、mean KL 0.000755。
- `llama-perplexity` c512 (`/tmp/ppl_test.txt`):
  - 既定 W4/W8: PPL **4.6191**、HBM 6454 MB、完走。
  - 汎用 V7 (`KUNLUN_PP_FAST=0`): PPL **4.4669**、HBM 5008 MB、完走。
  - V7 + PP 高速経路: 13 チャンク中 9 チャンクで停止し、PD0 が **Kernel execution timed out** (900 秒) で ERROR。soft reset 0 で復旧。
  - PP W8 のみ: HBM 8052/8064 MB で最終 lm_head (M=256) の確保に失敗し OOM。

### その他の確認

- ライブラリ標準検証: 30/30 PASS。`k200-q4-defaults-test`、`k200-common-q4-bench`、`k200-q6-reupload-test`、row-gather wave60/wave102: PASS。
- V7 統一の状態保存/復元は bitwise 一致、KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- 最高温度 63 C、`THERMAL_ABORT` なし。最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 問題点

### 1. 高: 既定ではレイアウト問題が解決していない

既定 (`KUNLUN_PP_W4=1`, `KUNLUN_PP_W8=1`) は PP W4/W8 レイアウトのままで、decode は V7 融合経路に入れない。TG は 14.51 tok/s、`verify.sh` は失敗する。prefill と decode が同じ V7 レイアウトを使うのは `KUNLUN_PP_W4=0 KUNLUN_PP_W8=0` のときだけ。既定を V7 へ切り替えるか、PP W4/W8 重みでも M=1 decode を使える経路が必要。

### 2. 高: V7 統一 + PP 高速経路の PPL ハング

V7 統一設定で llama-perplexity c512 を実行すると、9/13 チャンクで停止し、PD0 のカーネルタイムアウトを起こした。同じ PPL は `KUNLUN_PP_FAST=0` の汎用 V7 では完走する (4.4669)。M=26 の smoke、M=256 の generic V7、llama-bench の V7 は完走するため、PP 高速経路の V7 tail (attn-only 後の M=256 FFN) と汎用 V7 経路の組み合わせ、または V7 変換後の状態に起因する可能性が高い。切り分けと修正が必要。

### 3. 高: PP W4 の精度劣化

既定 W4 は `verify.sh` の NMSE 基準 (0.01) を超え (0.012538)、teacher-forced logits の NMSE は V7 の約 8.5 倍 (0.034882 対 0.004084)。PPL も 4.4669 から 4.6191 へ +3.4% 悪化する。行列単位の NMSE 上限 0.02 は end-to-end の品質を保証しない。既定のヒューリスティックを有効にするには、品質基準の見直しや対象行列の削減が必要。

### 4. 高: W4/W8 混在の Gate/Up で誤ったカーネルを選択

`pp_prefill_execute()` の Gate/Up は `L.wg->pp_w4_ready()` だけを見て `k_gu_w4` / `k_gu` を選ぶ。gate と up が異なるレイアウトになると、W4 カーネルが W8 重みを読む。`KUNLUN_PP_W4_PROJS=g` で意図的に混在させた検証では、PP 高速経路が compile したうえで logits が NMSE 1.146、mean KL 7.91 と破壊された。`KUNLUN_PP_W4_MAX_NMSE` による行列単位フォールバックでも混在し得る。両方が W4 のときだけ W4 カーネルを使うか、混在時は decline/W8 へフォールバックする必要がある。

### 5. 中: PP W4 の W8 フォールバックがメモリ計画外

W4 選択時に確保する storage は W4 サイズだが、NMSE 超過時は追加で W8 用 `w8_data` を確保する。`common_q4_size()` / `CommonQ4Info.payload_bytes` はこの追加分を反映しないため、フォールバックする行列が多いと HBM 使用量が計画を超える。PP W8 のみの PPL は 8052 MB で OOM した。

### 6. 中: API/バージョン/文書の未更新

`common_q4_size(k,n,tensor_name)` と名前付き `CommonQ4Weight` コンストラクタを追加したが、バージョンは 0.7.17 のまま。名前なしの旧 API は PP W4 を選択できないため、名前あり/なしでサイズとレイアウトが異なる。呼び出し側が混在すると割り当てサイズ不足や意図しない PP W8 選択が起きる。新しい環境変数、W4 ヒューリスティック、名前依存の選択、PP W8/W4 のフォールバックは `README.md` / `DEFAULTS.md` / ABI 文書に未記載。ABI 追加としてバージョン更新と文書更新が必要。

### 7. 中: モデル名依存のハードコード

PP W4 の既定 smart モードは `blk.2..28` と `ffn_gate/ffn_up/attn_output` などの tensor 名に依存し、Llama 7B 固有の層範囲をライブラリ内に固定している。名前が一致する別モデルや layer split でも W4 が選択され得る。PP 高速経路の 32 層条件とも独立にレイアウトだけが変わるため、適用範囲をモデル/コンテキスト単位で管理する必要がある。

### 8. 中: V7 変換経路の状態管理

`neox_scales_cache` は scales のポインタだけでキャッシュし、`CommonQ4Weight::generation()` を見ない。重みを再アップロードして同じアドレスが再利用された場合に古い scales を使う可能性がある。V7 変換用の 86.5 MB スクラッチ、K cache の in-place 変換、PP 永続 KV シャドウの組み合わせは検証範囲が限られ、PPL ハングの原因候補でもある。

### 9. 低: 新カーネルの単体テストなし

PP W4 GEMM/GU、V7→PPW8 変換、Q/K deinterleave、K cache neox→norm の単体テストはなく、検証は LLM の logits/PPL に依存している。`k200-common-q4-bench` は PP W4/W8 経路を通らない (内部で PP W8 を無効化し、名前なし重みを使う)。混在 GU のような選択バグを検出できない。

## 未対応

今回の統合ではコード修正を行わず、上記の問題を記録した。既存の項目 (PP W8 の decode 退行、HBM、pos/kv_slot の wait、グローバル NeoX フラグ、永続 KV シャドウなど) のうち、今回の変更で解消・悪化したものは上記のとおり。
