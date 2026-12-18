# 担当1: 設定・ケース管理・大規模データ処理

- `production_120s_no_search.json`: train=200000, validation=10000, test=10000 を明示。120 TCG秒、121状態、120適用S、履歴60、warmup=0、Mamba-2のみ。
- 物理・19特徴・宇宙天気定義は参照元を維持。中央差分h=3.0、位置Huber delta=1mと安定性検査値も維持。
- `load_config` は読取と検証のみ。抽選、mkdir、Fortran起動を行わない。旧schema、探索設定、旧ラベル/manifest再利用設定は拒否。
- `CaseStore` はSQLiteをread-only接続し逐次読む。ケース条件は更新・削除トリガーで保護。`load_or_create_case_store` だけが明示的に抽選し、case行・seed・RNG状態・進捗を同一トランザクションで保存する。
- splitは残数からseed付きで逐次抽選する。一様な割当と正確な件数を保ち、全件のpermutation配列は作らない。日時と六軌道要素は独立した一様乱数。データ欠損を理由に再抽選しない。
- SQLiteは共有ファイルシステムに不適切なWALを使わない。ケースの書込みは修正先出力内だけ。データは既存mamba2_2/runtime_dataを読取参照する。
- preflightは既存coverageパーサへ空のcase列を渡して資源メタデータだけ取得し、ケース別判定を逐次JSONLと集約summaryへ保存。22万件の状態dictをlist化しない。
- `scripts/prepare_run.py` は設定を読むだけ。将来のplanや収集を開始しない。

## 検査範囲

限定単体 `tests/no_search/test_config_cases.py` は4件だけの人工条件、途中失敗再開、同seed再現、条件変更拒否、不変行、mock coverage逐次集計を検査する。NativeSession/open_sessionとsubprocess起動を即失敗するmockで封鎖する。実Fortran、データ生成・学習・自己走行・軌道評価、E2Eは実行しない。

実データの有効範囲、実Fortran、GPU学習、閉ループ精度、22万件の実抽選とI/O時間は未確認。

## 実施結果（2026-11-24）

- 構文のみのcompile: config/cases/preflight/prepare_run/担当単体の5ファイル成功。pycなし。
- 設定読取CLIとhelp: 成功。220000件という設定値と120秒/121点を確認。実ケース抽選なし。
- 限定単体: `python -B -m pytest tests/no_search/test_config_cases.py -q -p no:cacheprovider --basetemp=_checks/tmp/config_cases_retry`、4 passed in 0.14s。4件の人工条件だけを2つのSQLiteへ作成。
- 初回は共通conftestがtorch import時のldconfig読取まで封鎖してsetup失敗。親がimport順を修正後に全4件成功。軌道計算や学習への到達はなし。
- 実Fortran、GPU学習、閉ループ、実データcoverageは未実行・未確認。
