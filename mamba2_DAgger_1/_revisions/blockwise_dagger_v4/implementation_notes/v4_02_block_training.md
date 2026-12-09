# 担当2 AIブロック学習の実装・限定確認

担当ファイルはorbit_policy/ml.py,datasets.py,tests/units/test_block_training_v4.pyのみ。v3/旧root/物理/モデル構造/損失式は変更なし。

train_policies(training_scope=...)を必須にし、BlockCatalogViewの実クラス/currentblock/initialgen0またはpostgen0+1を照合する。TeacherDatasetもviewを必須にし、全refとload済episodeのblockを再検査する。旧blockへ戻すreplay/cumulative entryは拒否する。

初回train-00000/gen0のみfit_scalerを呼び、normalization_contract(mode/sourceblock/sourcephase/sourcegeneration/データ指紋)を統計JSONへ含めfingerprintを再計算する。以降は前phaseのscalerを読むだけで再集計しない。validation/testや過去block原データはscaler更新に使わない。

初回→同blockpost、前blockpost→次blockinitialだけをhandoffとして許可。checkpointversion4にscope/blockwise/normalization/元のloss-search-protocol-data-source契約を保存する。モデルbestと同時に保存されたoptimizer状態を同じsnapshotから読み込み、重みとoptimizerを引き継ぐ。現在phase内resumeはlastのscope/dataset/scaler/source/RNG/sampler/optimizerの一致が必要。別block/phaseや旧v3を黙って再開しない。

最終専用 **22 passed in0.21s**（console値は親最終統合が正）。初回の失敗はblock_data未配置と、その後の人工catalogの公開API不一致で、依存配置/fixture側修正後に全件成功。本体の制約は緩めていない。

検査はscope/firstscaler限定/frozenstats/currentblock Dataset/torch tensor checkpoint保存再読込/legacy拒否/偽modelと偽optimizerへの同snapshot復元/AST eval-no_grad-noFortranのみ。_fit、optimizer.step、model.fit、実Fortran、教師探索、学習、GPU、DAgger、評価、E2Eは実行していない。実機学習/optimizer CUDA復元/精度/速度は未確認。
