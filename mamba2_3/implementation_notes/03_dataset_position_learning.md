# 担当3：Dataset・位置損失学習・checkpoint

## 変更

- `orbit_policy/datasets.py`: 新schemaの状態/適用S/NRL対応を検証し、旧教師ラベルは拒否。SQLite catalogからケース参照だけを保持し、int64の累積offsetでサンプル位置を求める。デコード配列はLRU最大8ケース。24,000,000個のサンプルtupleや全特徴配列を作らない。ケース内shuffleも1ケース分のみ。
- `orbit_policy/features.py`: 初回train・generation 0のユニークな履歴観測行だけを1パスで標準化集計。人工paddingや未使用最終端点を重複算入しない。case_ids配列を件数とstream fingerprintへ置換。OnlineHistoryに残っていた15特徴チェックを19へ修正。特徴定義、LMST/宇宙天気の式・順序は変更しない。
- `orbit_policy/ml.py`: catalog遅延読込API、Mamba-2限定。testはDataset/標準化/学習用fingerprint/モデル選択で使用しない。validationは初回gen0のみ、追加データはtrainのみ。追加世代は初回scalerを固定し、前世代best重みから開始する。実際の現在モデル出力Sから局所位置損失を計算し、AdamWへ接続する。
- bestはvalidation改善時のみ保存、lastは毎epochの現在重み・optimizer・RNG・sampler・early-stop状態を保存する。非改善epochでもbest重みへ戻さない。`policy_batch_loss`、`save_epoch_checkpoints`、`restore_training_state`を小さなmock単体で検査できる形に分離した。
- `orbit_policy/position_loss.py`: 書込先を新プロジェクト内に限定し、native identityを純粋なcontracts APIへ移動。3D距離Huber、h=3.0、delta=1 m、stability factors=[0.5,1,2]・許容値・失敗時停止・Sをclipしない方針は維持。
- `tests/no_search/test_dataset_loss_checkpoint.py`: 人工配列、2秒fixture、小さなCPU nn.Linearのみ。実native open_session/constructorは常時失敗mock。全学習/収集/評価/pipelineは呼び出さない。

## 学習の意味

教師探索S、S=1の回帰、保存済み誤差の回帰は行わない。収集時点のDTM状態を固定し、その時点のモデルS、S+h、S-hから1秒先の3D距離Huberを評価する。中央有限差分のdL/dSを通常のautogradへ渡す局所勾配であり、120秒軌道全体の逆伝播でも最適S探索でもない。追加収集はAIが訪れた状態を増やすもので、これとは別に同じ局所有限差分を再学習時に計算する。

## 限定検査

AST構文検査は上記4ソースと担当単体テストの計5ファイルで成功。
担当単体テストは人工ケースの保存/再読込、遅延キャッシュ、120秒にも共通のoffset方式、causal padding、tとt+1の対応、no-label、旧schema拒否、gen0 train-only統計、LMST周期境界、中央有限差分→逆伝播→AdamWの1回更新、validation無更新、片側失敗/NaN/勾配不安定時停止、best/lastとoptimizer/RNG再開を確認する。

実行コマンド（限定mock単体のみ、実ジョブは開始しない）:

```bash
python -B -m pytest -q tests/no_search/test_dataset_loss_checkpoint.py -p no:cacheprovider --basetemp "$PWD/_checks/tmp/dataset_loss_unit"
```

実Fortran、GPU/Mamba-2学習、実データ収集、自己走行、閉ループ精度、全工程/E2Eは未実施。上記成功を本番動作確認とみなさない。
