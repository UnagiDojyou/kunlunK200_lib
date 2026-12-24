# 2PD Tensor Split V7 高速化のレビュー

2026-12-24。worktree `results/tp-v7-opt/lib` (branch `codex/tp-v7-opt`, 0.7.22 ベース) を現在の `main` (0.7.22, `1fbe0d8`) にマージして統合した。ライブラリは **0.7.23**。検証ログは `results/k200-tp-verify-20261224.T4UydV/` に保存した。

## 変更概要

- 2PD Tensor Split 用の TP prefill (`src/tp-pp.inc`)、TP M=1 decode、V7 attention、duplex/lookahead、peer P2P バッファ、TP wave60 カーネルを追加。
- 新しいカーネル: `kunlun-gu-down-wave60`, `kunlun-qkv1-rms-wave60`, `kunlun-rope-fa-wo-h16`, `kunlun-m1-fused-rope-fa-h16`, `kunlun-m1-pack-qkv1-tp`, `kunlun-tp-rope-kv-f16`, `kunlun-tp-wave60-gemv/gu/fa`。
- LLM 側は `tp-m1-decode.inc` (1135 行追加)、`tp-executor.inc`、`tp-v7-attention.inc`、`ggml-kunlun.cpp`、`ggml-backend-meta.cpp/header` を変更。
- 主な TP 環境変数: `KUNLUN_TP_DUPLEX`, `LOOKAHEAD`, `FA`, `RMS`, `W60`, `PP`, `HYBRID` (検証ではすべて 1)。このほか `KUNLUN_TP_L3_RES`, `KUNLUN_TP_RFW`, `KUNLUN_TP_PP_*` など多数の内部フラグがある。
- 開発者ブランチの版数不整合 (CMake 0.7.22 / `version()` 0.7.21 / llama.cpp 要求 0.7.21) を 0.7.23 に統一。

## ベンチマーク (Llama 2 7B Q4_0, ub512, 2PD Tensor Split)

| テスト | 0.7.22 ベースライン | 0.7.23 TP fast | 改善 |
|---|---:|---:|---:|
| PP512 | 804.7 | **3030.2** | 3.77x |
| TG128 | 52.0 | **79.8** | 1.53x |
| PG512+128 | 192.3 | **308.3** | 1.60x |

- TP fast r=1: PP 3030.2 / TG 79.76 / PG 308.3 tok/s。
- TP fast 20 回: PP 3031.0 / TG 79.79 / PG 308.2 tok/s。
- TP fast 50 回: PP **3025.1** / TG **79.56** / PG **306.2** tok/s、最高 68 C。タイムアウトなし。
- ベースラインはマージ前の 0.7.22 `main` で測定。統合ビルドの TP フラグ未設定は下記のハングのため比較に使用していない。

## 数値・安定性

- 512 トークン teacher-forced logits は、統合ビルドの TP fast で開発者の `tp512.bin` と **完全一致** (SHA-256 `4b9d85...`)。`orig512.bin` (V7) とは異なる。
- V7 とのスコア比較:
  - N=128: V7 PPL 3.126731 / TP 3.158436 (+1.014%)、top1 125/128、KL(V7||TP) 0.005187。
  - N=512: V7 PPL 2.903205 / TP 2.899578 (-0.125%)、top1 501/512、KL 0.004133。
  - TP は bitwise 一致ではなく、128 トークンでは小さな劣化がある。
- `verify.sh`: rc=0 (TP fast 環境で実行)。ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload PASS。
- 101 トークン / batch64 の状態・KV ライフサイクルは前バージョンで確認済みの範囲だが、今回の TP 変更では 2PD 専用の状態チェックは実施していない。
- 2PD TP fast の 20/50 回反復は完走、PD0/PD1 のエラーなし。

## 問題点

### 1. 高: TP 環境変数未設定の 2PD が generation でハングする

TP fast の 7 フラグを設定せず、`KUNLUN_V7_GEMV=1 KUNLUN_V7_WAVE60=1 KUNLUN_PP_W4=0 KUNLUN_PP_W8=0` だけで `-sm tensor` を実行すると、prefill ベンチマークは完走後に generation 1/1 で停止し、PD0/PD1 が `Kernel execution timed out` になった。両デバイスを soft reset して復旧した。0.7.22 の 2PD では同じ条件で 804.7/52.0/192.3 tok/s が出ていたため、TP 変更による既定経路の退行である。

`fast` の 7 フラグを設定すると 50 回反復まで安定する。少なくとも以下のいずれかを実施する必要がある。

- 2PD で必要な TP フラグを既定値にする、または
- TP フラグ未設定時に従来の 2PD 経路へ安全にフォールバックする、または
- 2PD 利用時は必ず全フラグを設定するよう強く文書化・起動時検証する。

### 2. 中: TP フラグの文書化不足

検証で必要な 7 フラグ (`KUNLUN_TP_DUPLEX`, `LOOKAHEAD`, `FA`, `RMS`, `W60`, `PP`, `HYBRID`) は、開発者ブランチの DEFAULTS に記載がなく、結果ディレクトリの `fast` を見る必要があった。今回 DEFAULTS/README に追記したが、コード側の既定値・フォールバックは未修正。多数の内部 `KUNLUN_TP_*` フラグもドキュメントがない。

### 3. 中: V7 との数値差

TP fast は bitwise 一致ではなく、N=128 の PPL が +1.0%、top1 が 125/128、N=512 で top1 501/512、KL 0.0041 の差がある。既存の 1PD と同等の精度を要求する用途では追加確認が必要。開発者の `tp512.bin` とは一致している。

### 4. 中: 新しい TP カーネルのテスト不足

新しい TP カーネル、P2P、duplex/lookahead、TP M=1 融合経路の単体テストはない。検証は 512-token logits 一致、2PD fast の 20/50 回反復、`verify.sh` に限られる。HBM 使用量の追加測定も行っていない。また、2PD の数値検証に使ったカスタム `smoke.cpp`/`smk` (tensor mode) は結果ディレクトリにあり、リポジトリの `examples/kunlun/llm-smoke` には tensor mode がない。

### 5. 中: コード規模と環境依存の経路選択

TP 変更はライブラリ約 1,900 行、llama.cpp 約 1,300 行で、複数の TP 経路が多くの環境変数で切り替わる。未設定時のハングは経路組み合わせの検証不足を示している。環境変数を初回 init 時に読む箇所 (例: `KUNLUN_TP_W60` によるカーネルロード) もあり、プロセス中に切り替えると不整合になり得る。

### 6. 中: 版数と互換性

TP ブランチは CMake 0.7.22、`version()` 0.7.21、llama.cpp 要求 0.7.21 と不整合だった。0.7.23 に統一し、ホストライブラリ・カーネル・llama.cpp を同時に再ビルドする必要がある。TP の初期コードは 0.7.22 と同梱の PP4/FA 変更を含むため、マージ時に 4 ファイルの競合が発生した (CMakeLists, gu-swiglu-wave60, pair dequant, m1-decode)。今回は TP 側を採用して解決し、単一PD検証は通過している。
