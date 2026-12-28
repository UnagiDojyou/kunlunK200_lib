# KunlunK200 single-PD M=1 最適化の統合レビュー

> 対象コミット SHA: `72a45190db26f235e43d6f8c2d20cd45519399fb`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-18。worktree `k200-tg1pd-35-lib` の未コミット差分 (`a9cc9ea` 基点) を確認し、`main` に統合した。

> 2026-12-19 追記: 項目 1, 2, 3, 4, 5, 6, 9, 10 は `docs/tg1pd-35-fix-report.ja.md` の修正で対応した。項目 7 (wave60 フォールバックの性能崖) と 8 (メモリ) は未対応。

## 変更概要

- `M1DecodeWorkspace` に single-PD 用の `m1_submit_1pd_attn()` / `m1_submit_1pd_ffn()` / `m1_submit_1pd_final_lmhead()` を追加。
- single-PD M=1 用の融合カーネル群を追加 (`kunlun-m1-rope-kv-qpeak-h32`, `kunlun-m1-flash-attn-fused-h32`, `kunlun-m1-rope-flash-attn-h32`, `kunlun-m1-fused-rope-fa-h32`, `kunlun-q4-q8-gemv-wave60/102`, `kunlun-gu-swiglu-q8-wave60/102`, `kunlun-v7-wave60/102-dequant-w8`, `kunlun-sdnn-rms-pt`, `kunlun-lmhead-w8-lf`, `kunlun-q4-q8-gemv-down-k11008`)。
- Common Q4 に V7 `wave60` / `wave102` 重みレイアウトと `v7_ws_cl` スクラッチを追加。`common_q4_size()` は両レイアウトのバイト数も考慮する。
- Q6_K 出力向けに full/lf W8 SDNN パックと、opt-in の Q4 wave60 パック (`KUNLUN_LMHEAD_Q4`) を追加。
- `common_q4_get_rows_async()` を追加。
- M1 ワークスペースのバッファを L3 優先 (`M1L3Buf`) に変更した。

## 確認結果

- ライブラリのビルドと `install-tg1pd-35` へのインストール: 成功。
- ライブラリ標準検証 `tools/verify.sh`: 30/30 ガード付きテストが PASS。
- `k200-p100-bounds-test`、`k200-swiglu-contract`: PASS。
- LLM 7B Q4_0 single-PD の融合経路: 32 層 compile を確認。FA on・ctx 1024 の teacher-forced logits 比較は NMSE 0.001867、mean KL 0.003656 でリポジトリ基準内 (詳細は llama.cpp 側レポート参照)。
- `k200-common-q4-bench`:
  - `KUNLUN_V7_GEMV=0` の F32 4096x4096 M=1: PASS (implementation NMSE 4.2e-14)。
  - `KUNLUN_V7_WAVE60=0 KUNLUN_V7_WAVE102=0` かつ V7 既定 ON の F32 4096x4096 M=1、および既定 wave60 の F32 M=1 (4096x4096、4096x11008、11008x4096、8192x4096) と F32 4096x4096 M=128: `Kunlun runtime error -707` で中断。原因は下記「quantization() view」。
  - F16 4096x4096 M=1: implementation NMSE 3.94e-5 で既存の 1e-10 基準を超過 (W8 Slim 統合時から既知の F16 旧レイアウト精度問題)。

## コード上の問題点

### 1. 高: Q6_K 重みの再アップロードで M=1 キャッシュが無効化されない

`Q6KWeight::upload()` は `w8_ready` と `w8_sdnn_ready` をリセットするが、今回追加した `w8_sdnn_full` / `w8_sdnn_lf` / `q4_w60_data` と各 `*_ready` フラグをリセットしない。同じ `Q6KWeight` オブジェクトを新しいデータで再アップロードすると、M=1 の `q6_k_matmul()` と `m1_submit_1pd_final_lmhead()` が旧重みのパックを使い続ける。再アップロードのテストがないため検出されていない。`upload()` 冒頭で全キャッシュを破棄する必要がある。

### 2. 高: Common Q4 の row-gather が wave60/wave102 レイアウトを考慮しない

`common_q4_get_rows()` と新規の `common_q4_get_rows_async()` は `weight.data()` と `scale_offset` をそのまま `kunlun-get-rows` に渡す。このカーネルは Micro32Bank/KMajor レイアウトを前提とするため、wave60/wave102 が選択された重みでは誤った行を返す。7B の埋め込み (N=32000) は wave 対象外なので今回の検証では露見しないが、K=4096/N<=16384 の Q4_0 埋め込みを持つモデルや公開 API 利用者には影響する。レイアウト非対応の拒否か、wave 対応の gather 実装が必要。

### 3. 高: `CommonQ4Workspace::quantization()` が V7 M=1 / W8 PP 経路で無効なポインタを返す

`common_execute()` の V7 M=1 早期 return は `last_rows` / `last_kp` / `last_components` だけを設定し、`last_values` / `last_scales` を設定しない。W8 PP 経路も同様。そのため `quantization()` は components 非 0 なのに null ポインタを返す。`k200-common-q4-bench` はこの view を D2H コピーするため、`Kunlun runtime error -707` で中断する。V7 M=1 と W8 PP の両経路で `last_values` / `last_scales` を設定する必要がある。これは今回の LLM 推論経路には影響しないが、公開診断 API と単体テストの契約違反。

なお `bench/common-q4-bench.cpp` は M=1 の view を常に 2 コンポーネント (4*kp+1024 バイト) と仮定してコピーする。V7 M=1 は `components=1` のため、ライブラリ側を修正してもテスト側のコピー長の修正が必要。

### 4. 中: `common_q4_get_rows_async()` に重なり検証がない

同期版 `common_q4_get_rows()` は output/indices/weight の重なりを検出して拒否するが、非同期版は同じ検証を行わない。また起動後のステータスを呼び出し側へ返す手段がなく、無効なインデックスを起動前/後に検出できない。ヘッダの「Invalid IDs return false」コメントは同期版にのみ当てはまる。async API の所有権・完了・エラー契約を明記し、重なり検証を追加する必要がある。

### 5. 中: 公開 API / ABI の更新が不十分

- 新規公開 API (`common_q4_get_rows_async`, `m1_submit_1pd_*`, `CommonQ4Weight::v7_wave60/102`, `v7_ws_cl_data`) を追加したが、ライブラリバージョンは 0.7.15 のまま。
- wave60/wave102 は `CommonQ4Info.layout=1`, `scale_order=1` のまま内部表現が変わる。ABI 文書 (`docs/q4-common-ABI.json`) の `payload_bytes = Np*Kp*9/16` は wave102 の小 N 形状で成立しない。`common_q4_size()` が正であり、`CommonQ4Info.payload_bytes` はそちらを使うが、生バイトを読む利用者には非互換。
- `KUNLUN_V7_WAVE60/102`, `KUNLUN_M1_FAST`, `KUNLUN_QKV1`, `KUNLUN_WO_PT`, `KUNLUN_LMHEAD_Q4`, `KUNLUN_W60_CHAIN`, `KUNLUN_L3_RES`, `KUNLUN_1PD_PROFILE` は DEFAULTS/README に未記載。既定 ON のものと opt-in のものが混在する。

### 6. 中: 新規 M1 API の呼び出し契約がヘッダにない

`m1_submit_1pd_*` は 4096/11008/32-head の 7B 形状を前提にした固定カーネルを起動し、呼び出し側が `runtime_mutex()` を保持していることを前提とするが、ヘッダにその契約がない。入力形状・アラインメント・重なりの検証も行わない。`m1_cache_norm_w_l3()` は norm 重み 16384 バイトを無条件にコピーし、`norm_w` / `ffn_slot_map` / `qkv1_src` は生ポインタをキーにしたキャッシュで、アドレス再利用や再アップロード時の無効化がない。公開 API とするなら検証と契約を追加し、内部 API とするならヘッダから隠すのが安全。

### 7. 中 (性能): wave60 既定が汎用 M=1 経路を締め出す

`common_execute()` の汎用 M=1 分岐は `!w.v7_wave60` を条件とする。`KUNLUN_V7_WAVE60=1` が既定のため、融合経路が使えない single-PD M=1 は W8 Prefill 相当の経路に落ちる。実測では 7B Q4_0 single-PD TG が融合経路 45.47 tok/s に対し、融合無効時 2.83 tok/s、wave60/102 を無効化すると 18.11 tok/s。汎用 M=1 経路を wave 対応にするか、wave 選択を融合経路の利用条件に限定する必要がある。

### 8. 中: メモリ使用量

single-PD 7B の `xpu_smi` ピークは融合経路で HBM 5,936 MB / L3 15 MB、融合無効時で HBM 4,916 MB / L3 12 MB (どちらも ctx/bench 条件は同じ)。融合経路の `qkv1` 合成パック (層ごとに wave60 パックを保持) などにより約 1 GB 増える。HBM 8 GB の単一 PD では、context を 1024 に跨ぐ計測で 6,193 MB まで増えた。長 context や大きいバッチでは余裕が小さい。`M1L3Buf` は L3 確保失敗時に HBM へ無言でフォールバックするため、性能低下の原因がログに残らない。

### 9. 低: テストの既定追従

- `k200-q4-defaults-test` は既定 (V7_GEMV=1) で `Q4_DEFAULTS_FAIL` になる。`KUNLUN_V7_GEMV=0` では全ケース PASS。テストが想定する M=1 ストリーム経路が V7 により bypass されるため。
- llama.cpp の `examples/kunlun/verify.sh` は厳密 Q4 の `kunlun-gemv-bench` を `GGML_KUNLUN_REQUANT_I8=0` で実行するが、既定の `GGML_KUNLUN_COMMON_Q4=1` では A8 近似になるため FAIL する。`GGML_KUNLUN_COMMON_Q4=0` では PASS。
- 上記の `k200-common-q4-bench` の quantization view 問題と F16 精度基準超過もテスト側/既存問題として残っている。

### 10. 低: 環境変数のスナップショット

wave レイアウト選択と `common_q4_size()` は呼び出し時に環境変数を読む。`CommonQ4Weight` 構築後にフラグを変えると、アップロード時の `require(upload_sz <= payload_bytes)` が失敗して中止しうる。DEFAULTS の「重みのアップロード前に設定」に加え、構築時に設定を固定するか、変更を検出して明示エラーにする方が安全。`KUNLUN_V7_WAVE60/102` を切り替えたときの挙動が既存の 7B テストで確認されていない。
