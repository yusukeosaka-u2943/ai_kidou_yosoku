# 専門4：ブロック単位学習の独立レビュー

2026-12-08。所有変更はtests/units/test_independent_v4.pyと本メモのみ。V4_CONTRACTを読んでから実装を読み取り、共有ソースは変更していません。v3/元target/mamba2_2/既存成果物/ジョブには操作していません。

## 読取レビュー

- BlockCatalogViewはSQLで現在train blockを絞り、initialはgen0、postはgen0+1。callerがblock欄やartifact IDを偽装してもcanonical metadataと比較して基底load前に拒否。validation/testの参照は教師Dataset/標準化へ入れない。
- TeacherDatasetはBlockCatalogView必須。データ・履歴配列は既存の有界case cacheで、以前のblockは次の学習Datasetへ戻さない。
- scalerはtrain-00000のinitial/gen0だけで求め、normalization contractとfingerprint付きで以後固定。後のblockで再fitしない。
- 現在blockのINITIAL bestを同block DAggerとPOSTへ、前block POST bestを次INITIALへ渡す。学習scope/前段phase/モデル/損失/応答/プロトコル/scaler/sourceが不一致なら拒否。weightsとoptimizerは同じ保存snapshotから復元し、旧checkpointを新方式と誤読しない。
- run_allはvalidation収集→blockごとの4段階→test収集→最後block POST bestの評価。最終の累積全train fitはない。完了phaseは保存物/契約/元モデルのhashを検証して再利用し、退役blockの欠けたphaseを再学習しない。
- validationは既存eval/no_gradの実走行位置指標。testは最後だけ。教師探索はtrain guardで、物理/特徴/損失/ケース抽選ソースはv3と同じ。

この読取範囲で、新たなblocking欠落は見つかりませんでした。これは実機での本番動作を確認した意味ではありません。

## 実施した限定検査

専用ファイルだけを、既存Linux venvで実行：**13 passed in0.13s**。JUnitは_checks/blockwise_v4/independent_units.xml。

内容は人工metadata・小Tensor・ASTに限定：旧block排除、artifact偽装拒否、current identityへ旧/testの変更が混ざらないこと、global Dataset拒否、正しい前POST BEST、later scalerfit拒否、weights/optimizer同snapshot、異block/phase再開拒否、val→loop→testの順番・最終fit無し、validation eval/no_grad・minibatch Fortran無し、val/test教師禁止、物理/features/loss/caseRNGコードSHA不変。

各実stage/native/process/model fitting/optimizer構築を即失敗するguard付き。_fit、optimizer.step、実Fortran、ビルド、教師生成、GPU学習、DAgger、評価、全工程/E2E（mockを含む）、実データ転送/削除、RAID probeは実行していません。実行成果は少数のテスト一時ファイルとXMLだけです。

## 実機未確認・解釈上の制限

Fortran/CUDA・実閉ループ精度、実学習の継続・中断からの復帰、計算時間・本番メモリ/容量は未確認。PCHIPの近似誤差/範囲外停止はv3の制限を維持。

現在block以外を再学習しないことは検査しましたが、モデル内に残る過去の影響が等しくなる保証はありません。入力尺度は最初の2,000ケースの統計で固定され、後のblockを学ぶにつれて過去の条件を忘れる可能性があります。元データは保存し続ける仕様なので保存量自体は大きく減りません。
