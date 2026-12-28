# KunlunK200 single-PD M=1 最適化の修正レポート

> 対象コミット SHA: `72a45190db26f235e43d6f8c2d20cd45519399fb`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-19。`tg1pd-35-integration-review.ja.md` の項目 1, 2, 3, 4, 5, 6, 9, 10 を修正した。項目 7 (wave60 汎用フォールバックの性能崖) と 8 (メモリ) は対象外として残している。

## 修正内容

1. **Q6_K 再アップロードのキャッシュ無効化**: `Q6KWeight::upload()` で `w8_sdnn_full` / `w8_sdnn_lf` / `q4_w60_*` と各 ready フラグ、`w8_data` / `w8_scales` / `w8_sdnn_shard` を破棄するようにした。
2. **row-gather の V7/wave 対応**: `common_q4_get_rows()` と `common_q4_get_rows_async()` は V7 重み (super96/wave60/wave102) を `common_legacy_storage()` で Micro32Bank に復元してから gather する。初回のみ復元してキャッシュし、出力/インデックス/復元バッファの重なりを検証する。
3. **quantization view の設定**: `common_execute()` の V7 M=1 と W8 prefill の早期 return で `last_values` / `last_scales` を設定するようにした。
4. **async GET_ROWS の契約**: 非同期版も descriptor、重なり、インデックス範囲を起動前に検証する。ヘッダと `docs/get-rows/GET_ROWS.md` に完了条件と検証範囲を明記した。
5. **API / ABI / version**: ライブラリを 0.7.16 に更新し、`version()` も 0.7.16 を返す。`CommonQ4Weight::generation()` を追加。`docs/q4-common-ABI.json` の payload 式と V7 ストレージ説明を更新し、新 env フラグを `DEFAULTS.md` に記載した。llama.cpp の system-library 要件を 0.7.16 に更新した。
6. **M1 API の契約とキャッシュ**:
   - `m1_submit_1pd_attn/ffn/final_lmhead` に `runtime_mutex()` 保持、非同期完了、形状・アラインメント・重み V7・デバイス・スカラー引数の fail-fast 検証を追加し、ヘッダに契約を明記した。
   - `m1_submit_1pd_ffn` に `layer_idx` を追加し、`ffn_slot_map` を廃止した。
   - 直接読み出しに変えて norm 重みの生ポインタ L3 キャッシュを廃止し、`qkv1` 合成パックは `CommonQ4Weight::generation()` で再アップロード/オブジェクト再利用を検出するようにした。
9. **テストの既定追従**:
   - `k200-q4-defaults-test` は V7 を明示的に無効化してストリーム既定を検証する。さらに wave102 の env スナップショットと世代更新のテストを追加した。
   - `k200-common-q4-bench` は診断ビューのレイアウト (V7 単一コンポーネント、旧 2 コンポーネント、W8 prefill の q_hi/q_lo、M>1) を区別して再構築する。実装誤差の上限は厳密経路 1e-10、V7 legacy 1e-4、W8 prefill 3e-4 とした。
   - `examples/kunlun/verify.sh` は厳密/requant テストで `GGML_KUNLUN_COMMON_Q4=0` を明示し、モデルテストでは既定の 1 に戻す。
   - 追加テスト: `k200-q6-reupload-test`、`k200-get-rows-test` の async/重なり/無効 ID 検証。
10. **環境変数のスナップショット**: `CommonQ4Weight` 構築時に V7 wave60/wave102 のレイアウト選択を固定し、`upload()` はその選択を使う。`common_q4_matmul` 系の payload 検証は環境変数を再読せず、base サイズ以上であることだけを確認する。これによりアップロード後に env を変えても既存ハンドルを解釈し直さない。

### 追加で見つけて修正した問題

Q6_K の M=1 LM-head カーネルは 4 クラスタにタイルを配分するため、N=64 では一部クラスタが 0 タイルになりカーネル例外を起こした。`q6_k_matmul()` の M=1 分岐と `q6_ensure_w8_sdnn_full()`、および M1 final API の検証に N>=256 を追加した。Q6 再アップロードの回帰テストは N=256 で実施している。検証中にこの N=64 テストで PD0 が一度 `ERROR` になったが、`/usr/local/xpu-4.33.0/tools/soft_reset 0` で復旧し、最終状態は両 PD `RUNNING`、`errinfo=no error` である。

## 検証結果

- ライブラリ標準検証 `tools/verify.sh`: 30/30 PASS。
- `k200-p100-bounds-test`、`k200-swiglu-contract`、`k200-q4-defaults-test`、`k200-q6-reupload-test`: PASS。
- `k200-common-q4-bench` (全 PASS):

| 形状 | dtype | impl NMSE | 上限 |
| --- | --- | ---: | ---: |
| K=4096 N=4096 M=1 (wave60) | f32 | 1.65e-4 | 3e-4 |
| K=4096 N=4096 M=1 (wave60) | f16 | 3.94e-5 | 1e-4 |
| K=4096 N=11008 M=1 (wave60) | f32 | 1.71e-4 | 3e-4 |
| K=11008 N=4096 M=1 (wave60) | f32 | 1.75e-4 | 3e-4 |
| K=8192 N=4096 M=1 (wave102) | f32 | 3.88e-5 | 1e-4 |
| K=4096 N=4096 M=128 (wave60) | f32 | 1.70e-4 | 3e-4 |

- `k200-get-rows-test` を合成 Q4 重みで実行:
  - wave60 (K=4096, N=8192): bitwise=1、invalid ID / async / 重なり検証 PASS。
  - wave102 (K=4096, N=512): bitwise=1、invalid ID / async / 重なり検証 PASS。
- llama.cpp `examples/kunlun/verify.sh`: rc=0。single/layer/row のモデル検証も PASS。
- 7B Q4_0 single-PD 融合経路: 修正後も 32 層 compile。teacher-forced logits は修正前とビット単位一致 (`max_abs=0`, `nmse=0`)。CPU 比較は NMSE 0.001867、mean KL 0.003656 で変更なし。
- `llama-bench` (single PD, ub128, 3 回): PP 230.165、TG 45.498、PG 115.178 tok/s。修正前 (230.126 / 45.472 / 114.958) と同等。
- 修正後の検証で最高温度 63 C、`THERMAL_ABORT` なし。

## 残課題 (今回未対応)

- 項目 7: `KUNLUN_V7_WAVE60=1` の既定で、融合経路を外れた single-PD M=1 は W8 prefill 経路に落ちる (TG 2.83 tok/s、wave 無効で 18.11 tok/s)。汎用 M=1 の wave 対応またはフォールバック時の警告が必要。
- 項目 8: 融合経路の HBM ピークは約 5.9 GB (ctx 1024 跨ぎで約 6.2 GB) で、L3 も 15 MB 使用する。長 context や大きいバッチでの余裕は小さい。
