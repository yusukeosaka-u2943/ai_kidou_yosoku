# 120秒・探索なし版の仕様と後日の実行手順

この版は `mamba2_2` を読み取り専用の参照元として作成した別プロジェクトです。
今回はコード修正、静的検査、内容を限定したmock単体だけを実施します。
22万ケースの抽選、実データ生成、Fortranビルド/軌道計算、学習ジョブ、自己走行収集、閉ループ評価、E2Eは実施していません。
検査の最終結果・変更一覧は `VALIDATION_REPORT.md`、`CHANGELOG_FILES.json` を参照してください。

## 実験を分離する場所

- 参照元: `../mamba2_2`。ここへ書き込むコード/実行設定を持たせていません。
- 変更先: この `orbit_policy_120s_no_search` フォルダー。
- 出力: `runs/production_120s_no_search_v5/` のみ。
- ビルド: この版の `build_120s_no_search/`。旧ビルドはコピー・流用しません。
- 共有入力（読取のみ）: `../mamba2_2/runtime_data/`。
- ビルド時のNAIFソース（読取のみ）: `../mamba2_2/external/naif/toolkit/`。
- 旧プログラムや説明書の参考資料は `reference_legacy/` に `.txt` として隔離しました。通常CLIやpytestから実行されません。
- 旧runs/checkpoint/仮想環境/cache/buildはコピーしていません。依存ライブラリの追加・環境変更もしていません。

書き込み先は実パスを解決してこの版の配下か検証します。旧結果や旧checkpointを新schemaとして読みません。
共通データを別の場所へ移す場合は、新版内部へ置いて設定を変更し、別出力先を使ってください。実行途中の設定変更やケース差替えは拒否します。

## ケース条件

| split | ケース数 | 1ケース | 積分区間 | 通常の状態点 |
|---|---:|---:|---:|---:|
| train | 200,000 | 120 TCG秒 | 120 | 121 |
| validation | 10,000 | 120 TCG秒 | 120 | 121 |
| test | 10,000 | 120 TCG秒 | 120 | 121 |
| 合計 | 220,000 | | | |

日時は2015-03-01 00:00:00 UTC以上、2026-03-01 00:00:00 UTC未満。計算終了のUTC包絡もこの範囲に収めます。
a−R_E=400〜600km、e=0〜0.015、i=0〜180度、Omega/omega/M0=0〜360度。
日時と六軌道要素は独立一様乱数、splitは保存したseedと残数に基づく割当で正確な件数にします。
seed・抽選結果・RNG進捗は `cases.sqlite3` に保存します。抽選は明示的plan時のみ、初回import/設定読込では行いません。
既存ケースは変更/削除禁止トリガーで保護し、条件変更で黙って再抽選しません。
必要データの有効範囲はplanのcoverage監査で確認し、不足時は失敗を報告して停止します。欠測を0にしたり抽選し直したりしません。

## 維持した物理・特徴

重力主要項0次＋空気抵抗、既存の風モデル・時刻/座標系・単位・積分精度とFortran本体を維持しました。
入力は既存と同じ60時刻×19特徴。履歴開始は `repeat_initial_v1`、warmup=0です。
ケースを短くしたことによる追加warm-upはありません。t=0から判断し、Sは符号付き絶対値として1 TCG秒ごとに適用します。出力クリップはありません。

19特徴の順序: RTN位置3、RTN速度3、NRLとの差の位置3、NRLとの差の速度3、log10(補正前DTM密度/rho_ref)、前回S、地方平均太陽時sin、cos、F10.7、ap、Ap。
各履歴時刻のDTM位置と既存FortranのUT1/経度変換を使います。
F10.7はDTMと同じ24時間前の観測日値補間、apは現在/次3時間点間補間、Apは当UTC日AP_AVGを日内一定とする既存定義です。
これは過去再解析実験です。補間の次の行や当日平均等、実時間では未確定の情報を含み得ます。予報実験と解釈しないでください。

## 保存schemaとsplitの用途

schema: `orbit-policy-120s-no-search-v5`。
各ケースは `collections/000/{split}/{case_id}/episode.npz` に保存します。

| 項目 | 形状 / 意味 |
|---|---|
| times, reference_times | [121]、0..120 TCG秒 |
| states | [121,6]、DTM現在状態、GCRF m / m/s |
| reference | [121,6]、同じ日時/初期状態からのNRLMSIS 2.1状態 |
| features | [121,19]、各時点の因果的履歴用特徴 |
| decision_times | [120]、0..119の区間開始時刻 |
| applied_S | [120]、実際に適用したS。正解ラベルではない |
| metadata | case/epoch/初期軌道要素/split/世代/schema/完全性/native identity/固定policy identity/履歴方式 |

train/validation/testの初回はすべてDTMをS=1で120秒進めます。S=1を教師ラベルとして学習しません。
actions/teacher_S/behavior_actions/candidates等の旧ラベルフィールドは拒否します。候補探索ファイルは作らず、完了判定・再開・Datasetに不要です。
各caseのcheckpoint、完了・失敗は新しい `episode_catalog.sqlite3` とケースディレクトリに保存します。

- train: 現在状態から現在のモデルSで1秒伝播し、重み更新に使用。
- validation: 同じ局所1秒位置損失を重み更新なしで計算し、best選択・early stoppingに使用。
- test: 初回データと後日の最終閉ループ確認だけ。学習Dataset、標準化、学習fingerprint、モデル選択に使用しません。

履歴窓はcaseとsplitをまたぎません。全時系列を一括展開せず、ケースごとの遅延読込と8ケースLRUを使います。
標準化は初回trainの実観測判断行だけをone-pass集計し、履歴補完の重複行を数えません。追加世代ではこの標準化を固定します。

## 位置損失・重み更新・自己走行

現在のモデルが出したSで、保存されたDTM現在状態/時刻から1秒先へ伝播し、同時刻のNRL位置との3D距離にHuberを適用します。
XYZごとのHuberや教師S回帰は使いません。保存済みS=1誤差をそのまま損失の正解にする処理もありません。
有限差分h=3.0、位置Huber delta=1m、h/2・h・2hの安定性検査と閾値は参照元を維持しました。
S,S±hの伝播は同じ現在状態/時刻を固定した勾配推定で、最適S探索ではありません。失敗・非finite・不安定な勾配は停止させます。
ネットワーク内部は通常の逆伝播、更新はAdamWです。120秒全体を逆伝播する方式ではありません。

best.ptはvalidation過去最良、last.ptは各epochの現在重み・optimizer・RNG・sampler・early-stop状態です。
非best epochでもbest重みへ戻さず続けます。中断再開は同じrunのlastを使います。

追加生成（CLI名dagger）は、前世代best Mamba-2を固定し、同じtrainケースを初期状態から再走行します。
AI自身が訪れた状態/履歴、実適用S、NRL状態を保存し、初回trainと合わせて同じ位置損失で再学習します。
教師S模倣のDAggerではありません。validation/testは追加収集・追加学習へ混ぜず、勾配は引き続き有限差分で接続します。
この運用設定はMamba-2のみで、MLPやQは起動しません。

## 後日の実行コマンド（今回未実行）

各工程は明示的に分かれています。全工程の一括実行入口はありません。
新schemaのため、旧教師・旧checkpointから継続せず新しい出力先を使います。
以下のビルド・plan以降は、後日ユーザーが本番開始を決めてから実行するコマンドです。

### 0: 既存の仮想環境を有効化したシェルでPythonを確認

```bash
cd "$HOME/ai_kidou_yosoku/orbit_policy_120s_no_search"
ORBIT_ACTIVE_PYTHON="$(type -P python || type -P python3)"
ORBIT_PYTHON="$("$ORBIT_ACTIVE_PYTHON" -c 'import sys; sys.prefix != sys.base_prefix or sys.exit("既存の仮想環境を有効化してください"); print(sys.executable)')"
export ORBIT_PYTHON
"$ORBIT_PYTHON" scripts/prepare_run.py production
"$ORBIT_PYTHON" -B -m orbit_policy inspect --config configs/production_120s_no_search.json
```

既存環境を使います。sudo、インストール、既存ジョブ停止は不要です。GPU/CUDA/公式Mamba-2とFortran用ツールが使えるかは後日の実機確認項目です。

### 1: この版専用Fortranをビルド

```bash
"$ORBIT_PYTHON" -B scripts/build_native_no_search.py --execute --jobs 4
```

Fortran本体は変更していませんが、旧ビルドをコピーしていないためこの別出力先へのビルドが必要です。
ソースを置くだけでは実行ファイルはできません。既存ディレクトリがある場合は一致を検証し、不一致なら上書きせず停止します。

### 2: ケース抽選とデータ範囲監査

```bash
"$ORBIT_PYTHON" -B -m orbit_policy plan --config configs/production_120s_no_search.json --execute
```

これは22万ケースの抽選を開始します。`data_coverage.json` が all_cases_ready=true にならない場合は、入力データの不足を確認してください。
実験条件や日時を自動変更する処理はありません。中断時は同じコマンドで確定済みケースを保って再開します。

### 3: 初回S=1収集（全split、探索なし）

```bash
"$ORBIT_PYTHON" -B -m orbit_policy collect --config configs/production_120s_no_search.json --execute
```

完了ケースは照合して再利用し、未完了は保存prefixから再開します。入力/コード/モデルが違う場合は拒否します。

### 4: 初回Mamba-2位置損失学習

```bash
"$ORBIT_PYTHON" -B -m orbit_policy train --config configs/production_120s_no_search.json --generation 0 --execute
```

### 5: train自己走行収集と追加学習

```bash
"$ORBIT_PYTHON" -B -m orbit_policy dagger --config configs/production_120s_no_search.json --generation 1 --execute
```

現在の設定は追加1世代です。世代別のモデルを別々に保存します。

### 6: 全学習・設定を固定した後、世代別120秒閉ループ評価

```bash
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config configs/production_120s_no_search.json --generation 0 --execute
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config configs/production_120s_no_search.json --generation 1 --execute
```

評価は学習を自動開始しません。未補正S=1とMamba-2を比較し、探索教師/最適定数Sを実行しません。
1秒先validationの損失と120秒の自己走行評価を別物として保存します。
各ケースのS/XYZ/RTN時系列、3D位置RMSE・最大誤差・未補正からの改善率・失敗率・計算時間を保存します。
大規模評価ではCSVと数値結果を基本とし、ケースごとの大量PNG自動生成は行いません。
従来の6000秒結果とはschema、出力先、評価時間を分離します。

### 7: 保存済み結果の整合確認（軌道の再計算なし）

```bash
"$ORBIT_PYTHON" -B -m orbit_policy.verify_saved runs/production_120s_no_search_v5
```

この確認は保存ファイルを逐次読み、数値/時刻/schema/checksumを照合します。Fortranや学習は呼びません。

## 今回の確認の限界

構文/import/設定/helpと、実入口を即失敗mockで封鎖した限定単体だけです。小規模E2Eも行っていません。
Windowsの既存PyTorchはOpenMP DLL重複でimportできなかったため、環境を変えずLinuxの既存venvで限定単体を行います。
実Fortranの数値結果、GPU学習、閉ループ精度、実データの全期間coverage、22万ケースの処理時間/ディスク容量は未確認です。
確認した範囲でのエラー確認と、本番動作確認済みを区別してください。

---

## pythonc（スリープ抑止実行）対応について

このディレクトリ（`mamba2_3_pythonc`）は、`systemd-inhibit` ラッパーである `/usr/local/bin/pythonc` での実行に対応させた派生版です。

### 1. ラッパースクリプトで実行する方法（推奨）

仮想環境を有効化した状態で、以下のように各ステージを実行できます。

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_3_pythonc"
# 仮想環境を有効化してから実行してください
./scripts/run_pythonc.sh prepare
./scripts/run_pythonc.sh inspect
./scripts/run_pythonc.sh build 4
./scripts/run_pythonc.sh plan
./scripts/run_pythonc.sh collect
./scripts/run_pythonc.sh train 0
./scripts/run_pythonc.sh dagger 1
./scripts/run_pythonc.sh evaluate 0
./scripts/run_pythonc.sh evaluate 1
./scripts/run_pythonc.sh verify
```

### 2. pythonc コマンドを直接使う方法

```bash
pythonc -B -m orbit_policy collect --config configs/production_120s_no_search.json --execute
```

※ `--execute` を伴うステージを誤って通常の `python` で起動した場合も、`orbit_policy/pythonc_guard.py` が `pythonc` を自動検出してスリープ抑止下で再実行します（無効化する場合は `--no-pythonc` を指定）。
※ `pythonc` は内部で `PATH` 上の `python` を呼び出すため、**必ず仮想環境（venv）を有効化してから実行**してください。
