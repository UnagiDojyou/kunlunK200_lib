# PP→TG 安定性・速度修正のレビュー

> 対象コミット SHA: `a51ad06c3ecadc5a48cf03296055e2a57fb3a57e`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-22。worktree `k200-pp1pd-1500-lib` の差分 (`0746cbe` 基点) を確認し、`main` に統合した。ライブラリは 0.7.19。検証ログは `results/k200-pp1pd-pptg-20261222.Sh24yV/` に保存した。

> 2026-12-22 追記: 0.7.20 で V7 prefill を高速化したが、この文書のランダム TG タイムアウト問題は未解決のまま。詳細は `docs/pp1pd-1500-v7-prefill-review.ja.md`。

> 2026-12-23 追記: 0.7.21 で wave60 Q4 GEMV/GU に SM2LM バックオフを追加し、TG 単独 50 回、PP/TG 50 回、TG 単独 100 回のストレスを完走した。残りの M1/FFN カーネルおよび PP の直接 SM2LM サイトは未適用。詳細は `docs/pp1pd-1500-tg-timeout-fix-report.ja.md`。

## 変更概要

- `kunlun-lmhead-w8-lf`, `kunlun-w8-pp-gemm`, `kunlun-w8-pp-gu-swiglu`, `kunlun-w4-pp-gemm`, `kunlun-w4-pp-gu-swiglu` の `sm2lm_off` に、依存整数除算によるバックオフ (約 20-30 サイクル) を追加。K200 SDNN SM クロスバーのライブロック対策としている。
- V7 重みでも `pos0 == 0` の prefill で stateless なスクラッチ FA (`ws.k_hsd/v_hsd` を層ごとに使用) を選べるようにした。永続 KV シャドウは使わず、追加 HBM も不要。`KUNLUN_PP_FA=0` で無効化できる。
- 永続 FA シャドウは PP W8/W4 層で従来どおり使用し、V7 の stateless スクラッチ FA とは分離。スクラッチ FA 層では層ごとの `persist_valid_end` を 0 に戻す。
- ライブラリを **0.7.19** に更新。llama.cpp の system-library 要件も 0.7.19。

## 検証結果

### 正常系

- 既定 V7 `llama-bench` ub512 r=3: PP512 **1187.7**、TG128 **45.53**、PG512+128 **190.2** tok/s、HBM ピーク **6151 MB**、最高 63 C。
  - 前回 (V7 で永続 FA を無効化) の PP 939.2 から改善。永続シャドウなしで V7 の速度が回復した。
- 既定 V7 の `verify.sh`: rc=0、single/layer NMSE 0.000230 / mean KL 0.000755。
- 既定 V7 の llama-perplexity c512: 2 回とも PPL **4.4925** (scratch FA 経路)。
- 2 チャンク prefill (p1024): 935.2 tok/s。chunk 1 は scratch FA、chunk 2 は pos0>0 の非 FA/unpack 経路。
- 101 トークン、batch/ubatch=64 のライフサイクル検証で M=64 の scratch FA と M=37 の非 FA 経路を通過。状態保存/復元は bitwise 一致、KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload / row-gather は PASS。
- PP/TG 20 回反復 (`-p 512 -n 128 -pg 512,128 -r 20`): 完走 (PP 1181.5 / TG 45.49 / PG 190.1 tok/s、最高 64 C)。

### タイムアウトの再現

- **50 回反復 (`-p 512 -n 128 -pg 512,128 -r 50`)**: PP 50 回の後、**TG (generation) 36/50** で停止し、PD0 が `Kernel execution timed out` (soft reset が必要)。guard は 900 秒でタイムアウト、最高 65 C。
- **TG 単独 50 回 (`-p 0 -n 128 -r 50`)**: **generation 41/50** で停止し、同じく PD0 が `Kernel execution timed out`。PP 後のみの問題ではなく、TG 経路自体で再現した。
- 検証後は毎回 `/usr/local/xpu-4.33.0/tools/soft_reset 0` で PD0 を復旧し、最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 問題点

### 1. 高: ランダムタイムアウトは未解決

50 回反復と TG 単独 50 回の両方でカーネルタイムアウトが再現した。今回のバックオフは 5 カーネルにしか入っておらず、以下の 11 個の M1/FFN カーネルは依然として `sm2lm_off` のタイトポーリングをバックオフなしで使っている。

- `kunlun-q4-q8-gemv-wave60.xpu`
- `kunlun-gu-swiglu-q8-wave60.xpu`
- `kunlun-gu-swiglu-q8-wave102.xpu`
- `kunlun-gu-swiglu-q8.xpu`
- `kunlun-m1-flash-attn-fused-h32.xpu`
- `kunlun-m1-flash-attn-fused.xpu`
- `kunlun-m1-rope-kv-qpeak-h32.xpu`
- `kunlun-m1-rope-kv-qpeak.xpu`
- `kunlun-m1-fused-rope-fa-h32.xpu`
- `kunlun-m1-sum-res-rms-mul-q8.xpu`
- `kunlun-m1-sum-res-rms-mul-q8-4cl.xpu`

TG 単独で再現しているため、少なくとも TG が使うこれらのカーネル（または他の SM2LM ポーリング）が原因候補。`lmhead-w8-lf` へのバックオフだけでは不十分。全 SM2LM サイトへの適用、またはハードウェア/ファームウェア側の根本原因調査が必要。

PP 側でも `kunlun-pp-rms-quant.xpu`, `kunlun-pp-flash-attn.xpu`, `kunlun-pp-attn-out-quant.xpu` は `SM2LM` を直接呼んでおり、バックオフがない。PP→TG の長期安定性にはこれらも対象になる。

### 2. 中: バックオフは根因修正ではない

インラインの依存除算チェーンはハードウェア固有の回避策で、単体テストがない。追加した 5 カーネルでもバックオフが原因のタイムアウトを防げていないため、単にポーリング回数を増やすだけでは不十分な可能性がある。共有ヘルパー化、全カーネル適用、長時間ストレスの回帰テストが必要。

### 3. 中: scratch FA の適用範囲

V7 の stateless scratch FA は `pos0 == 0` かつ `mc` が 64 の倍数かつ 512 以下のときだけ。`pos0 > 0` では従来の非 FA/unpack 経路になる。今回の PPL、p1024、状態/KV 検証では問題ないが、長文の連続 prefill では速度が落ちる。永続 FA を使う PP W8/W4 層は引き続き外部 KV 更新の世代管理が未整備。

### 4. 既存の残課題

PP W4 opt-in の精度劣化、W4 の W8 フォールバック用追加バッファが `common_q4_size` の計画外、tensor 名依存の W4 ヒューリスティック、PP W4/W8 の永続 KV シャドウの世代管理は未対応。

## 結論

速度面では V7 PP が 939.2 → 1187.7 tok/s に改善し、scratch FA の安全性と PPL/verify/ライフサイクルは確認できた。ただし、**今回の主目的であるランダムタイムアウトは 50 回ストレスで再現しており、修正は未完了**。バックオフ未適用の M1/FFN カーネルを確認して追加対策が必要。
