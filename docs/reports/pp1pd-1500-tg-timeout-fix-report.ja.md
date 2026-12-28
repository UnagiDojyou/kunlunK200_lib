# ランダム TG タイムアウト修正レポート

> 対象コミット SHA: `a51ad06c3ecadc5a48cf03296055e2a57fb3a57e`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-23。worktree `k200-pp1pd-1500-lib` の差分 (`d6c46d0` 基点) を確認し、`main` に統合した。ライブラリは 0.7.21。検証ログは `results/k200-tg-timeout-20261222.9un6FP/` に保存した。

## 修正内容

- `kunlun-q4-q8-gemv-wave60.xpu` と `kunlun-gu-swiglu-q8-wave60.xpu` の `sm2lm_off` に、依存整数除算 1 回のバックオフ (約 12-15 サイクル、branchless) を追加した。
- 既定 V7 の単一PD M=1 decode が使う wave60 GEMV / GU 経路の SM ポーリングを対象にしている。
- 既存の `lmhead-w8-lf` と PP W4/W8 GEMM/GU の 2 回除算バックオフは変更なし。

## 検証結果

- 通常ベンチ (7B Q4_0, single-PD, ub512, r=3): PP512 **1469.8**、TG128 **45.40**、PG512+128 **189.9** tok/s。バックオフ追加による速度低下は軽微 (TG 45.51 -> 45.40)。
- **TG 単独 50 回**: 完走、45.40 tok/s、最高 64 C。0.7.19/0.7.20 で失敗した条件と同じ。
- **PP/TG/PG 50 回**: 完走、PP 1467.1 / TG 45.35 / PG 189.2 tok/s、最高 64 C。0.7.20 で TG 36/50 に失敗した条件。
- **TG 単独 100 回**: 完走、45.34 tok/s、最高 64 C。
- 合計 200 回の TG 反復でタイムアウトなし。検証中に PD0 のエラーはなく、最終状態も RUNNING。
- 既定 V7 `llama-perplexity` c512: **4.4925**。
- teacher-forced logits: NMSE 0.0040835 / mean KL 0.0035805、greedy 33/33 一致 (0.7.20 と完全一致)。
- `verify.sh`: rc=0。ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload は PASS。

## 残る問題点

### 1. 中: バックオフ未適用のカーネルが残る

今回追加したのは 2 カーネルのみ。以下の 9 個の M1/FFN カーネルは依然として `sm2lm_off` をバックオフなしでタイトポーリングしている。

- `kunlun-gu-swiglu-q8-wave102.xpu`, `kunlun-gu-swiglu-q8.xpu`
- `kunlun-m1-flash-attn-fused-h32.xpu`, `kunlun-m1-flash-attn-fused.xpu`
- `kunlun-m1-rope-kv-qpeak-h32.xpu`, `kunlun-m1-rope-kv-qpeak.xpu`
- `kunlun-m1-fused-rope-fa-h32.xpu`
- `kunlun-m1-sum-res-rms-mul-q8.xpu`, `kunlun-m1-sum-res-rms-mul-q8-4cl.xpu`

また PP 側では `kunlun-pp-rms-quant.xpu`, `kunlun-pp-flash-attn.xpu`, `kunlun-pp-attn-out-quant.xpu` が直接 `SM2LM` を呼び、バックオフがない。既定 V7 の wave60 経路では 200 回の反復を通過したが、wave102 / super96 / flash-attn / FP16 / PP の各経路での長期安定性は未確認。

### 2. 中: 根本原因ではなく回避策

インライン除算チェーンはハードウェア固有の回避策で、単体テストがない。1 回除算 (~12-15 cycles) と 2 回除算 (~20-30 cycles) の使い分けも根拠がコードコメントのみで、SM クロスバーのライブロックに対する正式なファームウェア/ハードウェア修正ではない。長時間の混合ワークロードでの回帰テストが必要。

### 3. 既知の残課題

- CDNN ストリームの必須化 (`xpu_stream_create` 失敗時に中断、無効化してもストリームは作成)。
- V7/PP 混在レイアウトかつ `use_fa=false` の K_hsd 同期境界。
- PP W4 opt-in の精度劣化、W4 の W8 フォールバック用追加バッファのメモリ計画外、tensor 名依存ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理。

## 結論

既定 V7 の wave60 GEMV/GU 経路へのバックオフ追加により、前回再現した TG 単独 50 回・PP→TG 50 回・TG 100 回のストレスをすべて完走した。速度低下は軽微で、PPL/logits/verify も一致する。ただし、バックオフは 2 カーネルのみで他経路には未適用であり、根本修正ではない点は残る。
