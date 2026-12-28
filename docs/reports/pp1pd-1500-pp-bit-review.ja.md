# PP4/V7 prefill 高速化・新メモリ配置のレビュー

> 対象コミット SHA: `1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-23。worktree `results/pp-bit-1223/lib` (branch `codex/pp-bit-1223`, base `a51ad06`) の差分を確認し、`main` に統合した。ライブラリは 0.7.22。検証ログは `results/k200-ppbit-20261223.F4nC4F/` に保存した。

## 変更概要

- V7 wave60 の prefill で、2 ブロックをまとめて展開する `kunlun-v7-wave60-dequant-ppw8-pair` と 9 KiB LUT を追加。128 トークン以上で次層 Q を QKV GEMM と並行して prefetch し、256 トークン以上で次層 WO も prefetch する。3 スロットを循環使用する。
- PP4 用の新しい W4 メモリ配置を追加。`q4-common.inc` で W4 の K タイルを port ごとに 2 個ペア化し、prefill 用 `w4-pp-gemm/gu` と M=1 decode 用 `kunlun-down-q8-pp4` / `kunlun-gu-swiglu-q8-pp4`、共通 `pp4-m1-stream.h` を追加。`m1_1pd_ffn_ready()` を追加し、単一PD FFN の PP4 融合 decode を許可する。
- QKV1 パック (`kunlun-m1-pack-qkv1`) と Q6 LF パック (`kunlun-q6-pack-lf`) をデバイス上で生成するように変更。`KUNLUN_QKV1` 既定 1。
- `KUNLUN_M1_FA_1024=1` で positions 512..1023 の M=1 decode で K 領域を V 用に再利用する。既定は opt-in (0)。
- `KUNLUN_PP_CDNN_WV` を自動化 (`gu`/`gud` の W4 FFN やチャンク長で V の prefetch wave 数を変更)。
- 空の CDNN ストリームと既存セッションのキュー衝突を `/proc/xpu/devN/sessions` で検出し、最大 2 回ストリームを作り直す `pp_same_queue` を追加。
- `scores` / `mask_tab` の確保を fallback 時まで遅延し、`ensure_s(512)` の即時確保を廃止。K_hsd/V_hsd は scratch FA 時のみ 4 MiB を確保。
- ライブラリを **0.7.22** に更新。

## ベンチマーク (7B Q4_0, single-PD, ub512)

既定 V7 (`KUNLUN_PP_W4=0`, `KUNLUN_PP_W8=0`):

| 入力 | 0.7.21 (参考) | 0.7.22 | 備考 |
|---|---:|---:|---|
| pp64 | - | 247.9 | 旧 V7 と同じ経路 |
| pp128 | - | 542.6 | |
| pp256 | - | 1002.3 | |
| pp384 | - | 1349.6 | |
| pp512 | 1469.8 | **1670.0** | 約 +13.6% |
| pp1024 | 1085.7 | **1200.8** | |
| tg128 | 45.40 | 45.40 | |
| PG512+128 (既定) | 189.9 | **174.3** | `KUNLUN_M1_FA_1024` 未設定 |
| PG512+128 (`KUNLUN_M1_FA_1024=1`) | - | **189.4** | 開発者 run-pp 設定 |

- PP4 W4 (`gud_2_28`, `KUNLUN_PP_W4=1`, `KUNLUN_PP_W8=0`, `KUNLUN_PP_W4_MAX_NMSE=1`, `KUNLUN_M1_FA_1024=1`, r=1): PP512 **2231.2**、TG128 **46.4**、PG **196.8** tok/s。M1 融合 decode が compile された。
- HBM ピーク: PP sweep 5371 MB、PG 6149 MB。最高温度 64 C。

## 数値・安定性

- 既定 V7 の PPL c512: **4.4925** (0.7.21 と一致)。
- 512 トークン入力 + 128 decode の teacher-forced logits: `KUNLUN_M1_FA_1024=1` で開発者の `afterT.bin`/`before.bin` と **完全一致** (SHA-256 08f2853...)。既定の未設定 (0) は 512 以降で異なる経路になり、生成トークンも一部異なった。
- PP4 W4 の PPL c512: `gu_2_28` **4.5461**、`gud_2_28` **4.6246** (V7 4.4925)。
- PP4 `gud_2_28` の M1 融合 decode と `KUNLUN_M1_FAST=0` generic decode の logits 比較: NMSE 0.00425、greedy 1 トークン差。融合経路は compile・実行されるが、generic と bitwise 一致はしない。
- 101 トークン / batch64 の状態・KV ライフサイクル: M=64/37 の prefill、状態復元 bitwise 一致、KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- `verify.sh`: rc=0、single/layer NMSE 0.000230 / mean KL 0.000755。ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload PASS。
- ストレス: TG 単独 50 回 (44.91 tok/s)、PP/TG/PG 50 回 (`KUNLUN_M1_FA_1024=1`, PP 1672.1 / TG 44.23 / PG 187.5) を完走、タイムアウトなし。最高 64 C。

## 問題点

### 1. 中: 既定の PG が `KUNLUN_M1_FA_1024` opt-in で遅くなる

`KUNLUN_M1_FA_1024` は既定 0。PG512+128 は 0 で 174.3 tok/s、1 で 189.4 tok/s (0.7.21 は 189.9)。開発者の `run-pp` は 1 を設定するが、ライブラリ既定では 512 以降の decode が従来の非融合経路になり、PG が悪化する。512+128 の logits も 0 と 1 で異なる。既定を 1 にするか、既定は 0 のままなら性能差と検証条件を明確に文書化する必要がある。

### 2. 中: PP4 W4 の品質と M1 融合経路の差分

`gu_2_28` / `gud_2_28` は opt-in の新メモリ配置で、PPL は V7 から +1.2% / +2.9% 悪化する。M1 融合 PP4 decode と generic decode の logits は NMSE 0.00425、greedy 1 トークン差があり、bitwise 一致を前提にしない方がよい。W4 の既定 smart モードや他 W4 設定は今回検証していない。

### 3. 中: 64 トークンの既知の初回不安定性

開発者レポートによると、旧 V7 の 64 トークンでは同一入力の 8 回反復で初回のみ他と異なる場合があり、新コードは 64 トークンで旧経路を使うためこの問題を解消していない。新コードでも 8 回対応比較は一致したが、初回の揺らぎ自体は残課題。

### 4. 中: `pp_same_queue` とストリーム

`/proc/xpu/devN/sessions` の KL1 形式を前提に、自分の PID のセッション数と ID の並びを解析して空きストリームを再作成する。Linux/KL1 以外では常に無効、形式変更や他クライアントの介入時は衝突を検出できない可能性がある。CDNN ストリームは今も必須で、`KUNLUN_PP_CDNN_DQ=0` でも作成される。ストリーム作成失敗時のフォールバックはない。

### 5. 中: 新しい非同期経路の検証範囲

pair dequant、早い Q/WO prefetch、3 スロット循環、PP4 M1 融合の同期は複雑で、新規カーネルの単体テストがない。今回の stress (PP/TG 50 回、TG 50 回) と 512+128 logits 一致で確認した範囲では問題ないが、混在レイアウト、長時間の decode、他シーケンスでの保証は限定的。W4 メモリ配置はホスト/カーネルを同時に再ビルドする必要があり、旧カーネルとの混在は危険 (0.7.22 でバージョンを分離)。

### 6. 既知の残課題

PP W4 の W8 フォールバック用追加バッファのメモリ計画、tensor 名依存ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理、CDNN ストリーム必須化などは残る。
