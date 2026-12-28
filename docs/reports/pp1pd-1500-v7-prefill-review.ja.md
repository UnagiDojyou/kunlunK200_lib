# V7 レイアウト prefill 高速化のレビュー

> 対象コミット SHA: `a51ad06c3ecadc5a48cf03296055e2a57fb3a57e`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-22。worktree `k200-pp1pd-1500-lib` の差分 (`4a2fdc5` 基点) を確認し、`main` に統合した。ライブラリは 0.7.20。検証ログは `results/k200-v7-fast-20261222.mbYdDs/` に保存した。

> 2026-12-23 追記: 0.7.21 で wave60 Q4 GEMV/GU に SM2LM バックオフを追加し、TG50/PG50/TG100 のストレスが完走した。詳細は `docs/pp1pd-1500-tg-timeout-fix-report.ja.md`。

## 変更概要

- 新しい `kunlun-v7-wave60-dequant-ppw8-cdnn` カーネルを追加。V7 wave60 から PPW8 への dequant を CDNN で行い、専用 XPU ストリーム (`stream_cdnn`) で **次層の Wq/Wk** と WV の先頭 wave を現層の計算と並列に prefetch する。
- 既存の SDNN dequant カーネルを single-port / nb=16 に変更し、wave 範囲 (`pack_wr`) 指定に対応。層 0 と WV の後半 wave で使用する。
- `kunlun-pp-neox-to-norm-f16` を拡張し、K_hsd (`[block][head][64][128]` FP16) から直接 K_cache を書き込めるようにした。use_fa 経路では RoPE カーネルの K_cache 書き込みを省き、K cache 変換を別ストリームで行う。
- `kunlun-pp-rms-quant` のパディング処理を fast path 化。
- RoPE の cos/sin 表を `(mc,pos0,base,scale)` でキャッシュ。
- V7 dequant 用スクラッチに CDNN 用 Q/K バッファ 2x16 MiB と 4 KiB LUT を追加。
- 新しい環境変数: `KUNLUN_PP_CDNN_DQ` (既定 1), `KUNLUN_PP_CDNN_KC` (既定 1), `KUNLUN_PP_CDNN_WV` (既定 11)。ライブラリを **0.7.20** に更新。

## 検証結果

- 既定 V7 `llama-bench` ub512 r=3: PP512 **1470.1**、TG128 **45.51**、PG512+128 **190.1** tok/s、HBM ピーク **6184 MB**、最高 62 C。
  - 前回 0.7.19 の PP512 1187.7 から約 24% 向上。TG/PG は維持。
- PP のみ 50 回反復: 完走、PP **1470.1** tok/s、最高 58 C。
- PP/TG/PG 20 回反復: 完走、PP **1469.1** / TG **45.45** / PG **189.4** tok/s、最高 64 C。
- 既定 V7 `llama-perplexity` c512: 2 回とも PPL **4.4925**（0.7.19 と一致）。
- teacher-forced logits (26 tokens): NMSE 0.0040835、mean KL 0.0035805、greedy 33/33 一致。0.7.19 と完全一致。
- 既定 V7 `verify.sh`: rc=0、single/layer NMSE 0.000230 / mean KL 0.000755。
- 2 チャンク prefill (p1024): **1085.7** tok/s（前回 935.2）。
- 101 トークン / batch64 の状態・KV ライフサイクル: M=64 の scratch FA と M=37 の非 FA 経路を通過。状態復元 bitwise 一致、KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- PP W4/W8 opt-in の PPL c512: **4.6191**（前回と一致）。persistent FA の K_hsd 経路も動作。
- ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload / row-gather は PASS。

## 問題点

### 1. 高: 既知のランダム TG タイムアウトは未解決

0.7.19 で PP/TG 50 回反復の **TG 36/50** と TG 単独 **41/50** で PD0 のカーネルタイムアウトを確認している。今回の変更は V7 prefill の dequant/K cache 経路のみで、M1/FFN のバックオフ未適用カーネル (11 個) や PP の直接 SM2LM サイト 3 個は変更していない。したがってこの問題は残っている可能性が高い。今回の検証は PP50 回と PG20 回までで、50 回 TG ストレスの再実行は行っていない。

### 2. 中: CDNN ストリームが必須になった

`init()` で `check(xpu_stream_create(&stream_cdnn))` を呼び、ストリーム作成失敗時は即中断する。`KUNLUN_PP_CDNN_DQ=0` や `KUNLUN_PP_CDNN_KC=0` を設定してもストリーム自体は作成され、K cache 変換などで使われるため、ストリーム非対応環境へのフォールバックがない。

### 3. 中: 非同期同期と混在レイアウトの境界

CDNN prefetch は次層の Wq/Wk と WV 先頭 wave を別ストリームで書くため、`xpu_wait(stream_cdnn)` と既定ストリームの wait の順序が重要。既定 V7 と pure PP W4/W8 は検証したが、V7 と PP W4/W8 が層単位で混在し、かつ `use_fa=false` (`pos0>0`) の経路では、前層の K_hsd 変換 (stream_cdnn) と次層の PP 非 FA 処理が共有 `k_hsd` を触る境界の同期が暗黙的で、レースの可能性が残る。`KUNLUN_PP_W4=1 KUNLUN_PP_W8=0` のような混在設定の長時間検証は未実施。

### 4. 中: 新カーネルの検証範囲

`kunlun-v7-wave60-dequant-ppw8-cdnn` は CDNN 専用ストリーム、32-bit オフセット、4 KiB LUT を使う。PPL と teacher-forced logits は既存経路と一致したが、単体テストや、`KUNLUN_PP_CDNN_WV` の境界値 (0, 1, my_waves 以上)、`KUNLUN_PP_CDNN_DQ=0` / `KC=0` のフォールバックは網羅していない。新規の環境変数も未文書化だったため、今回の統合で `DEFAULTS.md` に追記した。

### 5. 低: HBM 増加

CDNN 用 Q/K スクラッチ 2x16 MiB と LUT により、既定 V7 の HBM ピークは 6151 MB から 6184 MB に増えた。速度向上とのトレードオフ。

### 6. 既存の残課題

PP W4 opt-in の精度劣化、W4 の W8 フォールバック用追加バッファのメモリ計画外、tensor 名依存の W4 ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理は未対応。

## 結論

V7 prefill の速度向上は確認できた (PP512 1187.7 -> 1470.1、p1024 935.2 -> 1085.7)。PPL、logits、verify、ライフサイクル、W4/W8 opt-in PPL も既存と一致し、PP50 回と PG20 回の反復は完走した。ただし、既知のランダム TG タイムアウト問題は今回の変更では未解決で、CDNN ストリームの必须化と混在レイアウトの同期境界には追加検証が必要。
