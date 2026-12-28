# 2PD Tensor Split V7 高速化のレビュー

> 対象コミット SHA: `ee0dbfdad05213cd816f46aba141048c9e9d6bb1`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-24。worktree `results/tp-v7-opt/lib` の 2PD TP 変更を `main` に統合し、追加修正を **0.7.24** として適用した。検証ログは `results/k200-tp-default-20261224.pR1i5n/` (0.7.24) と `results/k200-tp-verify-20261224.T4UydV/` (0.7.23) に保存した。

## 変更概要

- 2PD Tensor Split 用の TP prefill (`src/tp-pp.inc`)、TP M=1 decode、V7 attention、duplex/lookahead、peer P2P バッファ、TP wave60 カーネルを追加。
- 新しいカーネル: `kunlun-gu-down-wave60`, `kunlun-qkv1-rms-wave60`, `kunlun-rope-fa-wo-h16`, `kunlun-m1-fused-rope-fa-h16`, `kunlun-m1-pack-qkv1-tp`, `kunlun-tp-rope-kv-f16`, `kunlun-tp-wave60-gemv/gu/fa`。
- LLM 側は `tp-m1-decode.inc`、`tp-executor.inc`、`tp-v7-attention.inc`、`ggml-kunlun.cpp`、`ggml-backend-meta.cpp/header` を変更。
- **0.7.24 修正**: 2PD TP fast path を既定化。未設定の `KUNLUN_TP_DUPLEX`, `KUNLUN_TP_LOOKAHEAD`, `KUNLUN_TP_FA`, `KUNLUN_TP_RMS`, `KUNLUN_TP_W60`, `KUNLUN_TP_PP`, `KUNLUN_TP_HYBRID` を 1 として扱い、明示 `0` で無効にする。DEFAULTS/README の記載も更新した。
- バージョンは 0.7.24。

## ベンチマーク (Llama 2 7B Q4_0, ub512, 2PD Tensor Split)

| テスト | 0.7.22 ベースライン | 0.7.23 TP fast 明示 | 0.7.24 既定 (TP 変数なし, 50 回) |
|---|---:|---:|---:|
| PP512 | 804.7 | 3030.2 | **3020.4** |
| TG128 | 52.0 | 79.76 | **79.29** |
| PG512+128 | 192.3 | 308.3 | **305.8** |

- 0.7.24 既定の r=20: PP3021.2 / TG79.3 / PG305.8 tok/s。50 回反復も完走、最高 68 C、タイムアウトなし。
- 単一PD は 0.7.24 既定で PP512 1675.5 / TG45.05 / PG173.8 (r=1)。速度低下なし。
- TP fast は 0.7.23 で PP512 3025.1 / TG79.56 / PG306.2 (50 回)。既定化による大きな速度差はない。

## 数値・安定性

- 0.7.24 既定 (TP フラグ未設定) の 2PD は、以前ハングした条件を含めて完走した。TG 単独、全ベンチ、50 回反復が完走。
- 512-token teacher-forced logits の基準値は開発者の `tp512.bin` (SHA-256 `4b9d85...`)。
- `verify.sh` は TP フラグ未設定の既定で rc=0 (single/layer/row)。ライブラリ標準検証 30/30 PASS、q4-defaults / common-q4-bench / q6-reupload PASS。
- `/tmp/ppl_test.txt` が存在しないため、PPL の再測定は今回実施していない。
- **追加検証で判明した問題**: 同一入力・同一設定でも TP の logits が実行ごとに変わる場合がある。明示 fast でも 4 回中 1 回 (2 行、max_abs 0.368、top1 512/512) 差分が出た。既定でも 5 回中 2 回が基準値と一致し、他の回は 43/114/340 行が変化し、top1 が 511/508/503 (512 中) になった。実行ごとの再現性がなく、TP 経路の並行処理・同期に起因する可能性が高い。

## 問題点

### 1. 解決済み: TP 環境変数未設定の 2PD ハング

0.7.24 で 7 個の TP fast スイッチを既定 ON にした。未設定の 2PD (`-dev KUNLUN0/KUNLUN1 -sm tensor`) は generation を含めて完走し、50 回反復でもタイムアウトしなかった。明示 `0` で個別に無効化できる。旧経路へ戻す明示 0 の組み合わせは今回再検証していない。

### 2. 解決済み: TP フラグの文書化不足

`DEFAULTS.md` と `README.md` を更新し、7 個のスイッチが既定 ON、明示 0 で OFF になることを記載した。追加の TP 調整変数が内部で使われる点も残る。

### 3. 高: TP 出力の非決定性

同一入力・同一設定でも TP の logits が実行によって変わる。明示 fast でも差分が確認され、既定化とは独立した問題である。512 トークンでは最大 340 行が変化し、top1 が 512 中 503 まで低下した。bitwise 検証の「一致」は 1 回の結果であり、再現性を前提にできない。TP の並行処理・P2P 同期・ワーカースレッドの競合調査が必要。

### 4. 中: V7 との数値差

TP は bitwise 一致ではなく、N=128 の PPL が +1.0%、top1 が 125/128、N=512 で top1 501/512、KL 0.0041 の差がある。上記の非決定性も含めて精度要件が厳しい用途では追加確認が必要。

### 5. 中: テスト不足

新しい TP カーネル、P2P、duplex/lookahead、TP M=1 融合経路の単体テストがない。検証に使った tensor mode のカスタム `smoke.cpp`/`smk` は結果ディレクトリにあり、リポジトリの `examples/kunlun/llm-smoke` には tensor mode がない。HBM 使用量の追加測定も行っていない。

### 6. 中: コード規模と環境依存

TP 変更はライブラリ約 1,900 行、llama.cpp 約 1,300 行。複数の TP 経路が多数の環境変数で切り替わる。環境変数を初回 init 時に読む箇所 (例: `KUNLUN_TP_W60` によるカーネルロード) もあり、プロセス中の切り替えで不整合になり得る。

### 7. 中: 互換性と既知の残課題

ホストライブラリ・カーネル・llama.cpp の同時再ビルドが必要。CDNN ストリーム必須化、V7/PP 混在時の K_hsd 同期境界、PP4 W4 の品質とフォールバックのメモリ計画、64 トークンの初回不安定性、`/proc/xpu` 依存の `pp_same_queue` は残る。
