# 1PD prefill/decode レイアウト修正レポート

> 対象コミット SHA: `4a2fdc59be9d286f9cc3184b62b96ba08f0a4a12`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `DEFAULTS.md` および `README.md` を参照）

2026-12-21。`pp1pd-1500-layout-review.ja.md` の項目 2, 4, 8 を修正し、V7 統一レイアウトを既定にした。検証ログは `results/k200-pp1pd-layout-20261221.hOy1pp/` に保存した。

> 2026-12-22 追記: 0.7.19 で V7 の scratch FA と SM2LM バックオフを追加したが、50 回ストレスで TG タイムアウトが再現した。詳細は `docs/pp1pd-1500-pptg-stability-review.ja.md`。

## 既定経路

- `KUNLUN_PP_W4` と `KUNLUN_PP_W8` の既定を **0** に変更した。未設定時は V7 wave60 レイアウトを使い、PP prefill は V7 重みをオンデマンドで PPW8 へ変換する。単一PD M=1 decode 融合経路（V7 要求）が既定で使われる。
- PP W4/W8 は明示的に `=1` を設定した場合だけ有効。PP W4 の形状判定は PP W8 の有効/無効から切り離し、W4 単独 opt-in も可能にした。
- ライブラリを **0.7.18** に更新。llama.cpp の system-library 要件も 0.7.18。

## 項目 2: V7 + PP 高速経路の PPL ハング

- V7 重みを含む prefill 呼び出しでは、永続 FP16 KV シャドウを割り当て・使用しないようにした (`any_v7` で `use_fa` を無効化)。V7 では K cache を decode 順へ戻す経路を使うため、NeoX 順の永続シャドウとの組み合わせを避ける。
- `pp_prefill_execute()` の先頭で `xpu_wait()` を追加し、前のグラフ/テールの非同期処理が残っていても PP 実行前に完了させるようにした。
- llama.cpp の pos/kv_slot ホスト読み出しに `check(copy)` と `check(wait)` を追加し、D2H レースを排除した。
- 変更後の既定 V7 で llama-perplexity c512 を 2 回連続実行し、いずれも完走 (PPL 4.5007)。V7 の 2 チャンク prefill (p1024) も 840.1 tok/s で完走。V7 の状態保存/復元と KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- 元のハングは after-reset で再現が不安定だったため、永続シャドウの組み合わせ除去と同期追加を恒久対策とし、PPL・2チャンク・ライフサイクルの回帰確認を行った。

## 項目 4: Gate/Up の W4/W8 混在

- ライブラリ `pp_prefill_execute()` で `L.wg->pp_w4_ready() == L.wu->pp_w4_ready()` を必須にした。
- llama.cpp の `single_pp_compile()` は混在する layer を含むグラフを `mixed W4/W8 gate/up` で decline する。
- `KUNLUN_PP_W4=1 KUNLUN_PP_W8=1 KUNLUN_PP_W4_PROJS=g` で gate のみ W4 にした場合、PP 高速経路が decline し、logits の破壊 (以前 NMSE 1.146 / mean KL 7.91) は解消した (NMSE 0.01736 / mean KL 0.00668。W4 量子化分の誤差は残る)。

## 項目 8: V7 変換経路の状態管理

- `neox_scales_cache` のエントリに重みの `generation()` を保持し、同じ scales ポインタでも世代が変われば再変換するようにした。
- V7 層では永続 FA シャドウを使わず、V7 の K cache 正規化順変換と永続シャドウが混在しないようにした。
- PP 実行開始時の `xpu_wait()`、V7 変換スクラッチ初期化時の待機、pos/kv_slot の D2H 待機を追加した。
- 永続シャドウを使う PP W8/W4 層については、引き続き `persist_valid_end` とキャッシュポインタによる再利用判定であり、外部 KV clear/状態復元の世代管理は残課題。

## 検証結果

- 既定 V7: `llama-bench` ub512 で PP512 **939.2**、TG128 **45.53**、PG **190.3** tok/s、HBM ピーク **6151 MB**。
- 既定 V7 の `examples/kunlun/verify.sh`: rc=0。single/layer NMSE 0.000230、mean KL 0.000755。
- ライブラリ標準検証: 30/30 PASS。`k200-q4-defaults-test`、`k200-common-q4-bench`、`k200-q6-reupload-test` は PASS。
- 既定 V7 の llama-perplexity c512: 2 回とも PPL 4.5007。2 チャンク p1024: 840.1 tok/s。
- 既定 V7 の状態/KV ライフサイクル: PASS。
- mixed Gate/Up テスト: PP 高速経路 decline、logits NMSE 0.01736 / mean KL 0.00668。
- 最高温度 62 C、`THERMAL_ABORT` なし。最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 残る課題 (今回の対象外)

- 項目 3 (PP W4 の精度劣化): 既定では W4 を無効化したが、`KUNLUN_PP_W4=1` の opt-in では verify が不合格となる可能性がある。
- 項目 5 (W4 の W8 フォールバック用追加バッファが `common_q4_size` の計画外)、項目 6 (モデル名依存ヒューリスティック)、項目 7 (PP W4/W8 の W4 精度/フォールバックのモデル一般化) は残る。
- 永続 FA シャドウを V7 で無効化したため、V7 PP512 は 1189.3 から 939.2 tok/s に低下した。必要なら V7 用の安全な永続化方式を別途設計する。
- 永続 KV シャドウの外部 KV 更新に対する世代管理は残る。
