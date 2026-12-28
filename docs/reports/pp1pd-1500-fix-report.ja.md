# KunlunK200 single-PD prefill W8 修正レポート

> 対象コミット SHA: `1ae74afd6662a266fdec3674da364dac9d5cf9e4`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-20。`pp1pd-1500-integration-review.ja.md` の項目 4, 5, 7 を修正した。検証ログは `results/k200-pp1pd-1500-fixes-20261220.043303/` に保存した。

## 修正内容

### 項目 4: PP ワークスペースのライフサイクル

- `PPPrefillWorkspace::Impl` のデストラクタで、保持する 10 個のカーネルコードを `xpu_free` し、device 選択と `xpu_wait` を実行するようにした。
- グローバルな `pp_fallback_ws[2]` を廃止し、`CommonQ4Workspace::Impl` に `pp_fallback` ポインタを追加。`CommonQ4Workspace` の破棄時に fallback workspace も破棄する。
- `PPPrefillWorkspace::Impl::init()` で device の変更を拒否し、1 ワークスペースを 1 PD に固定した。

### 項目 5: PP W8 と診断・テスト・別経路の整合

- `common_q4_matmul_pair()` は `pp_w8_ready` の重みを `WeightAbi` で拒否し、誤ったレイアウト読み出しを防ぐ。
- `common_q4_get_rows()` / `common_q4_get_rows_async()` は PP W8 重みを拒否する。
- `k200-q4-defaults-test` と `k200-common-q4-bench` は、レガシーな common-Q4 検証の間 `KUNLUN_PP_W8=0` を使用する (PP W8 は別の LLM 検証経路で確認)。
- `docs/common-q4.md` と `docs/get-rows/GET_ROWS.md` に、PP W8 は診断ビュー `components=0` で pair/row-gather 非対応であることを明記した。

### 項目 7: バージョン・ABI・文書

- ライブラリを **0.7.17** に更新 (`version()` も 0.7.17)。llama.cpp の system-library 要件も 0.7.17 に更新した。
- `CommonQ4Weight::upload` は 2 引数版と 3 引数版の overload にし、従来の 2 引数シンボルを保持しつつ NeoX フラグ付きの呼び出しを追加した。
- `docs/q4-common-ABI.json` に PP W8 の payload 式とストレージ説明を追加。`DEFAULTS.md` に `KUNLUN_PP_W8`, `KUNLUN_PP_FA`, `KUNLUN_PP_M512`, `KUNLUN_PP_STEP_PROFILE`, `KUNLUN_PP_FAST`, `KUNLUN_PP_DEBUG` を記載。`README.md` に 0.7.17 の節を追加した。
- `PPPrefillWorkspace` / `pp_prefill_execute` と PP W8 API のヘッダ契約コメントを追加した。

## 検証結果

- ライブラリビルド・インストール (0.7.17)、llama.cpp 再ビルド: 成功。
- シンボル確認: `CommonQ4Weight::upload(void const*, unsigned long)` と `... (void const*, unsigned long, bool)` の両方が exported。
- ライブラリ標準検証: 30/30 PASS。`k200-p100-bounds-test`、`k200-swiglu-contract`: PASS。
- `k200-q4-defaults-test`: PASS。
- `k200-common-q4-bench 4096x4096 M=1 f32`: PASS (`impl=1.65e-4`, limit `3e-4`)。
- `k200-q6-reupload-test`: PASS。
- `k200-get-rows-test` wave60 (4096x8192) / wave102 (4096x512): bitwise=1、invalid ID / async / 重なり検証 PASS。
- llama.cpp `examples/kunlun/verify.sh`: rc=0。
- PP 高速経路: M=26 で 32 層 compile、teacher-forced logits は修正前と一致 (mean KL 0.003636、greedy 33/33)。`K200_CHECK_STATE=1` で restored logits bitwise=1、`K200_CHECK_KV_MUTATIONS=1` / `K200_CHECK_KV_SHIFT=1` で overwrite / rollback / context-shift / restore / clear / zero-reuse が PASS。
- `llama-bench` (single PD, ub512): PP512 3360.0 tok/s、TG128 13.67 tok/s (PP W8 既定の decode 退行は残る)。
- 最高温度 63 C、`THERMAL_ABORT` なし。最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 未対応 (今回の対象外)

- 項目 1: PP W8 既定による単一PD M=1 decode の退行 (TG 45.5 -> 13.7 tok/s)。
- 項目 2: HBM 飽和 (ctx 1024 で OOM、`KUNLUN_PP_FA=0` で回避)。
- 項目 3: pos/kv_slot の D2H コピー後の wait/check。
- 項目 6: NeoX フラグのグローバル影響。
- 項目 8: PP W8 の適用範囲/フォールバック。
- 項目 9: 永続 KV シャドウの世代管理。
- 項目 10: プラン再コンパイル等の性能最適化。
