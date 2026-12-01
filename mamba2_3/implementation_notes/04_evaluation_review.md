# 担当4：評価処理・限定単体テスト・独立レビュー

## 変更

- `orbit_policy/evaluate_no_search.py`：後日用の明示的な評価job。学習を自動起動せず、固定したMamba-2 bestと初回S=1のcatalogを利用。NRLを再生成せず、同じcase/期間/初期状態/資源版を確認する。
- `orbit_policy/rollout.py`：既存の自分自身のDTM状態・因果的履歴で毎秒Sを出す処理を保持し、新schema/適用S/判断時刻/NRL時刻/世代を保存。NRL状態へのリセットやwarm-up追加なし。中断checkpoint、失敗prefix、strict出力先を保持。
- `orbit_policy/metrics.py`：case RMSEの平均ではなくSSE/endpoint数で合算。定数メモリ集約、失敗率、3D/RTN、S統計、計算時間を保存。caseとepochのcommutative digestで並列完了順への依存を除く。
- `orbit_policy/evaluation.py`：標準methodを未補正DTM/Mamba-2に限定。全時刻のXYZ/RTN/3D誤差・SをCSVへ保存。22万caseでの大量の自動PNG作成は行わない。
- `orbit_policy/verify_saved.py`：旧教師S/候補ファイルを要求しない新schemaの検証。episode/catalog/case/時刻/S/shaとCSVから独立に計算した3D/RTN指標を照合。GPU/Fortran/学習を呼ばない。
- `tests/no_search/test_evaluation.py`：小さな人工配列・2区間fake・一時ファイルだけの6単体。

## 保存と再開

評価先は `runs/production_120s_no_search_v5/evaluation/{generation}/{case_id}/`。
`mamba2.npz`/`mamba2.checkpoint.json`/`case_result.json`、各methodのCSV/metricsを保存する。
完全なcaseはschema/実験条件/モデル/各artifactのhash一致なら再利用し、失敗caseはprefixから再開する。
汎用case writer lockは、同hostで終了を確認できたPOSIX ownerだけ復旧し、稼働中のjobは操作しない。
世代/期間/評価kindを保存し、120秒閉ループ指標と1秒先validation Huberを区別する。

## 実施した限定検査

- 担当source5本＋test1本：`ast.parse`成功。
- 評価5モジュールimport成功、`python -B -m orbit_policy.verify_saved --help`成功。job dispatchなし。
- 最初の5単体：`5 passed in 0.08s`。
- 資源版照合を追加し、集約digest順序を変更後、その2箇所のみ再検査：`2 passed in 0.06s`。unique test数は6。
- testは `PYTHONDONTWRITEBYTECODE=1` / `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` / `-B`、一時先は当project `_checks/tmp/evaluation_units` と `_checks/tmp/evaluation_additional_units`。
- 入口mockはnative/子process/stageを即失敗。テストで呼ぶのは2区間の `policy_rollout` 単独、人工arrayのmetrics、保存検証helperのみ。`evaluate` stage、全工程、E2Eは未実行。

## 独立レビュー

- 通常のactive source/scriptにteacher/search import、scalar search、候補ファイル要求はない（参照用の隔離textは対象外）。Qの必須経路なし。
- parentへCaseStore sampling contract再照合を指摘し、`pipeline._manifest`側に `validate_case_store` が統合された。
- finite-differenceは現モデルSで同一state/timeを復元してS±hを評価し、trainだけautograd/AdamWへ接続。validationではmodel.eval/no_grad、test Dataset作成禁止、初回trainだけのscaler、追加trainのみを確認。
- best/lastは別ファイル、悪化epoch後にbestへ戻さずcurrent重みを継続。lastのoptimizer/RNG/sampler/early-stop情報から再開する設計を静的に確認。
- 参照元のpathは許可されたread-only runtime data/NAIF参照だけ。出力は `ensure_output_path` で新project内に限定。

## 未確認

実Fortran、実データの有効範囲、公式Mamba-2 GPU順逆伝播、実際の学習・自己走行・閉ループ精度、22万caseでの性能/容量は未確認。
この記録は静的検査と人工mock単体の結果であり、本番動作確認ではない。
参照元保全・統合全体の最終検査と本番コマンド記載は親担当。
