# 変更・検査報告（2026-11-24）

修正先: `\\172.18.110.109\yusuke\ai_kidou_yosoku\orbit_policy_120s_no_search`

親1名＋専門4名で、設定/ケース、収集/再開、Dataset/学習、評価/独立レビューを分担しました。
共有API・schema・ファイル所有範囲を先に `API_CONTRACT.md` で確定し、親が統合しました。
同時数制限のため、4人目は先の担当完了後に開始しています。
全担当へ実計算・本番・E2E禁止を明示しました。

## 変更内容と理由

| ファイル | 変更理由 |
|---|---|
| `orbit_policy/config.py`, `cases.py`, `preflight.py` | 120秒、明示200000/10000/10000件。抽選をimportから分離、SQLiteのseed/RNG/固定条件保存・再開、coverage逐次JSONL化 |
| `configs/production_120s_no_search.json`, `mock_unit.json` | 別schema/出力先、Mamba-2のみ、独立した小人工fixture設定 |
| `orbit_policy/collection.py`, `io.py` | 初回S=1・train自己走行の探索なし収集、実適用S保存、121状態/120区間、旧ラベル拒否、進捗/失敗/再開 |
| `orbit_policy/datasets.py`, `features.py` | 遅延case読込・8case LRU・小さいoffset索引、初回trainだけのstreaming標準化。既存19特徴/履歴方式を維持 |
| `orbit_policy/ml.py`, `position_loss.py` | 現モデルSで毎回局所位置Huber、FD→autograd→AdamW。train/validation/test分離、前best継承、best/lastとoptimizer/RNG再開 |
| `orbit_policy/__init__.py`, `contracts.py`, `storage.py`, `resources.py` | 新schema、実パス出力制限、case進捗catalog、共有入力と実行資源の固定fingerprint |
| `orbit_policy/pipeline.py`, `__main__.py`, `central_drag.py` | 探索なしの明示的段階実行。import/inspectでは抽選も起動もしない。run-all廃止、実工程は--execute必須 |
| `orbit_policy/native.py`, `history_mlp/simulator.py` | 新版内のwork/buildだけに出力。共有入力は読取のみ。大容量資源hashを明示工程開始時に計算し、case毎はstat照合して過剰な再hashを回避 |
| `orbit_policy/evaluate_no_search.py`, `evaluation.py`, `metrics.py`, `rollout.py`, `verify_saved.py` | 探索教師なしの120秒自己状態評価、3D/RTN/S/改善/失敗/時間、世代別保存・再開、順序非依存の定数メモリ集計、旧結果拒否 |
| `scripts/prepare_run.py`, `build_native_no_search.py` | 読取だけの設定確認と、別build先への明示的な将来用ビルド手順 |
| `tests/no_search/*.py` | 実入口を常時拒否するmock境界、小さな独立unit。既存suiteは実行しない |
| `README_120s_no_search.md`, `implementation_notes/*` | 仕様・保存項目・担当記録・後日コマンド・未確認事項 |

個別の変更/追加ファイルとSHAは `CHANGELOG_FILES.json` にあります。
元の探索実装・旧CLI/設定/テストは新版の `reference_legacy/` に.txtとして隔離し、標準経路から参照しません。
参照元のファイルや結果を削除したという意味ではありません。
Fortran本体と入力のコピー297ファイルは参照元とbyte hashが一致しています。外力/単位/座標/時刻/積分精度を変更していません。
依存ライブラリの追加・インストール・既存環境変更はありません。

## 探索を外した経路

- 初回plan/collect: train/validation/testすべてS=1。teacher_stepや候補探索を呼ばない。
- Dataset/train: actions・教師S・候補ログを読まない。現在モデルSから1秒先の位置損失を再計算する。
- dagger: 前best固定のtrain自己走行＋初回データと合わせた位置損失学習。教師Sは作らない。
- evaluate/verify_saved: 未補正DTMとMamba-2のみ。毎秒探索教師や最適定数Sを自動実行しない。
- 通常ソースのAST検索で、retired search import/callは0。旧ラベルを埋める代替実装もない。

S±hは現在状態固定の勾配プローブであり、探索を残したものではありません。
h=3.0、delta=1m、安定性設定は維持しました。符号付き絶対Sをクリップしません。

## 静的・入口検査

| 検査 | 結果 |
|---|---|
| Python構文AST | 44ファイル成功（本体・transport/build helper・scripts・専用tests） |
| import | 28モジュール/スクリプト成功 |
| 設定/inspect | train=200000、validation=10000、test=10000、合計220000、120秒、60×19、warmup=0、Mamba-only、h3/delta1を読取確認 |
| CLI入口 | package、build script、verify_savedの--help成功。実行指定なしのplanは拒否 |
| 誤起動防止 | native/process/case draw/stageをfail化。static import監査は_checks外へのopen書込も拒否 |
| 探索依存 | 通常ソースで旧探索call/import 0。候補ファイルなしの保存・Dataset検査成功 |
| 物理入力 | コピー297ファイル一致。数値検証ではなく静的byte比較 |
| 参照元保全 | 追跡360ファイルのSHA変更/欠損0。既存runsの2ディレクトリ維持 |

参照元で元から動くジョブがログを追記することはあり得るため、ログを凍結したという報告ではありません。
この作業は既存ジョブの停止/再起動を一切していません。

## 限定mock単体

| 専用ファイル | unique件数 | 確認内容 |
|---|---:|---|
| test_config_cases.py | 4 | 設定読込で抽選0、4人工条件だけのseed/SQLite再開・不変性、coverage人工集計 |
| test_collection_io.py | 10 | 2区間fakeで全split初回S1、時刻/状態/前S、失敗prefix再開、固定policy train限定、旧schema拒否 |
| test_dataset_loss_checkpoint.py | 8 | lazy Dataset・train-only scaler、test除外、19特徴/地方時、FD→CPU Linear逆伝播→AdamW1step、validation無更新、異常grad拒否、best/last/optimizer/RNG |
| test_catalog_cli.py | 6 | catalog保存再開、出力パス拒否、inspect無起動、共有資源stat、宇宙天気時刻/周期、last checksum破損拒否 |
| test_evaluation.py | 6 | rollout関数単独の2区間fake/再開/自己状態、RMSE/RTN/CSV/改善率、順序非依存stream集計、保存/資源版照合 |
| 合計 | 34 | 実工程のdriverは呼ばない |

統合時33件 `33 passed in 1.35s`、その後に追加したlast整合性の単独1件 `1 passed in 0.05s`。
証跡: `_checks/unit_results.xml`, `_checks/last_summary_unit.xml`。
個々の担当の事前検査は上記unique件数へ重複加算していません。

既存pytest suiteを走らせず、読んで確認した専用5ファイルだけを指定しました。
各テストの実NativeSession/open_session/process/stage入口をmockで即失敗させます。ケース抽選も16件超なら即失敗させます。
小さいfake collector/rollout関数とCPUの小型Linear helperだけで、collect_cases/train_policies/evaluate/pipeline等の実工程を実行していません。
小規模E2Eもありません。

## 未確認・後日の実機確認

- 実Fortranビルド・120秒伝播と、実宇宙天気/時刻/座標の数値対応。
- 公式Mamba-2 CUDA順伝播/逆伝播・GPU学習と実Fortran有限差分の数値安定性。
- 実データ全期間coverage、220000件の実抽選と入出力性能/必要容量/全体所要時間。
- AI自己走行120秒の位置RMSE/最大/RTN/失敗率と追加学習前後の精度。

Windows既存PyTorchはOpenMP DLL重複でimportできなかったため、その環境を変更せず、Linuxの既存venvで限定mockを確認しました。
Linuxにもインストール・環境設定変更はしていません。検査用環境変数は子プロセスだけに適用しています。
実データ生成・学習・自己走行・軌道評価・全工程・実Fortran・GPUジョブの開始は0です。
新版の本番runsとbuildディレクトリは作成されていません。人工ファイルは `_checks/tmp` 配下です。

後日実行するコマンドは `README_120s_no_search.md` の0〜7に記載しました。今回は記載のみです。
読み取り確認だけなら `python -B -m orbit_policy inspect --config configs/production_120s_no_search.json` です。
本番は別途専用build→plan→collect→train→dagger→世代別evaluate→保存検証の順で、各実工程に--executeが必要です。

結論は「静的検査と限定mockの確認範囲でエラーなし」です。実Fortran・GPU学習・閉ループの本番動作確認済みではありません。
