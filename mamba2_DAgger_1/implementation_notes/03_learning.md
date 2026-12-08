# 担当3: features / Dataset / Mamba2 / 学習

実装先は mamba2_DAgger_1 の担当所有ファイルのみ。参照 mamba2_2 は読み取り専用。

## 実装

- `features.py`: source の RTN 基底、19特徴の順序・SI単位、密度比、LMST/F107/ap/Ap 式は維持。履歴引数は秒でなく feature row index。row×50秒の参照時刻と valid/padded 件数を返す。t0 の実初期行反復で開始し、最初の完全履歴は t2950。OnlineHistory は19値、t0開始、50秒間隔に修正。観測行は copy して過去の天気値を保持。
- normalizer は gen0/train/collection の判断特徴行（本番 rows0..119）のみで streaming population mean/std。endpoint row120、padding、validation/test、後続世代を統計に混ぜない。後続世代は previous scaler の完全コピーを使用。
- `datasets.py`: TeacherDataset は train collection だけ。ケース metadata と prefix offsets のみ保持し、24百万行の index や履歴配列を一括生成しない。既定2ケースの LRU。履歴は同一ケース・同一世代内で再構築。教師の valid/identifiable/finite mask を使用し、未識別を明示除外。status/候補失敗/失敗行/未識別行/採用・除外件数を保持する。既定は failed と非unidentifiableの無効行を拒否し、有限 budget_limited は明示設定（config既定True）に従う。評価データの条件を教師回帰条件から分離。
- `models.py`: source Mamba2の式を保持。d_model32/layers2/d_state16/d_conv4/expand2/headdim16を固定。線形出力の signed absolute S を維持。学習入口は Mamba2 のみ。
- `losses.py`: Aの共通基盤を用意。`teacher_regression_weighted` が明示選択されたときだけ教師S回帰を許可。S residual だけが autograd の勾配源。prestate位置誤差は detach したサンプル重みであり、位置誤差を微分していない。Fortranや S±h 呼出は一切ない。
- `ml.py`: 現在の model を eval/no_grad で validation callback に渡す。モデル選択は `validation_position_rmse_m` のみ。train_S_regression_loss とメートルを別項目で保存。validation/test教師Datasetを作らない。非best epochもcurrent weightsを続行。best/last を分離し、lastからoptimizer/RNG/sampler/earlystopを厳密復元。後続世代初期値は前世代best。推論は RawPolicy / 凍結PolicyPredictor、Sへのclip/乗算/符号制約なし。

## 親統合で確定した学習目的（2026-12-02）

ユーザーはA方式を選択し、仮値としてmse、s_scale=1、position_scale_m=1m、position_weight_power=1、position_weight_max=100を承認。親が既定設定へ反映した。重み上限はSの制限ではない。Bは未実装。詳細・式はDESIGN_LOSS_A.md参照。

未設定/未選択の設定を明示停止する機能は残る。s_huber_deltaはmseでは使用しない。旧の位置Huber deltaを流用しない。Aの式はmean(detach(weight)×S residual loss)。テスト内の専用数値は実験仮値とは独立している。

親は標準化前のcatalog SHA照合、checkpoint設定からprocess-local stat cache除外を追加し、統合単体で再確認した。

## 検査と制限

- 担当6Pythonファイル AST 構文検査成功。
- 専用 `tests/units/test_learning.py` のみ限定実行、最終 **12 passed in 1.22s**。
- 人工100秒/2判断の小配列。CPU Linear(19,1) のみ3epoch×2rowの単体更新・中断再開・保存読込を検査。Mamba2 forwardは未実行。
- 同じCPU Linearで、悪化epochのcurrentがbestへ巻戻らないこと、分割再開と一括単体実行のcurrent weights/AdamW moments/RNG/samplerが一致することを検査。
- 中央conftestでsubprocess/native/pipeline実入口を拒否。専用autouseでcollection/rollout/validation/evaluationの実入口も拒否。
- `-B` / PYTHONDONTWRITEBYTECODE=1、pytest cache無効、出力先 `_checks/tmp/learning_50s`。最初のpytestはcwd未指定でimport収集停止、rootを設定して専用fileのみ再実行した。
- 全実Fortran/build/200000抽選/データ生成/収集/学習job/GPU/追加収集/実validation/実evaluation/E2E（模擬含む）は未実行。上記は隔離された単体検査であり実物理性能の検証ではない。
- `evaluation.validate_policy` の現policy50秒保持・dense位置RMSE実装は担当4との統合対象。親が最終統合とレビューを行う。
