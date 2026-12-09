# v4：現在の2,000ケースだけで学習するDAgger — 統合報告

2026-12-09。最新ユーザー指定に合わせ、**2,000ケースの初回学習→同じ2,000ケースのDAgger→同じケースの初回＋DAggerデータで追加学習→次の2,000ケース**へ進む実装を作成しました。次のブロックへ移った後、前のブロックのデータは学習へ戻しません。過去データの復習も、最後の全20万ケースによる累積仕上げ学習もありません。

コードは /home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/_revisions/blockwise_dagger_v4 に分離。参照したbrent_raid_mixed_v3、元mamba2_DAgger_1、mamba2_2、既存データ・重み・ジョブを変更していません。コピーは387ファイル/4,290,244bytesの小容量コード・設定・テスト・物理ソース・説明書だけです。旧runs/仮想環境/cache/build/大容量データはコピーしていません。

## 今回の学習対象

| 段階 | 学習に使うデータ | 初期化元 |
|---|---|---|
| train内1〜2000の初回 | その2,000ケースの初回gen0だけ | 最初だけ新しいモデル |
| 同じケースのDAgger | この段階は収集。初回bestを固定 | 同ブロック初回best |
| 同じケースの追加学習 | その2,000ケースのgen0＋gen1だけ | 同ブロック初回best |
| train内2001〜4000の初回 | **新しい2,000ケースのgen0だけ** | 前ブロック追加学習後best |
| 同じケースの追加学習 | 新しい2,000ケースのgen0＋gen1だけ | 同ブロック初回best |
| 最後 | 最後のtrain-00099のpost bestを評価 | 最終ブロックpost best |

上記のケース番号はtrain内の順序です。validation/testを含む全抽選順序のcase_id末尾とは必ずしも一致しません。train-00000〜00099の100ブロック。1ケース6000TCG秒、S50秒保持、120判断、50秒間隔60×19履歴、最古2950秒前、初期行補完を維持します。

「過去を使わない」は以後の**重み更新用データから除く**意味です。過去ファイルは保存し、再開の整合性確認と最終評価には利用できます。旧データの削除や退避は行っていません。過去の学習結果は引き継いだ重み・optimizer・固定標準化に残ります。

## 担当・変更ファイル・統合

親が最初にV4_CONTRACT.mdでschema/API/ファイル担当と実行禁止を固定しました。適用AGENTS.mdは確認した親階層/対象コード配下では見つかりませんでした。

| 担当 | 所有ファイル | 内容 |
|---|---|---|
| 1 読込境界 | block_data.py、test_block_data_v4.py | SQLで現在blockを限定。canonical metadataで旧artifact偽装を配列読込前に拒否。exactcaseIDs/gen/時刻/行数/hash/完了を確認 |
| 2 AI・checkpoint | ml.py、datasets.py、test_block_training_v4.py | BlockCatalogView必須、firstblock標準化固定、matched bestの重み＋optimizer、v4のphase/scope再開契約 |
| 3 実行順序 | blockwise.py、__main__.py、test_blockwise_v4.py | 現ブロック4段階、前段bestの厳密な引継ぎ、完了再利用、進捗・lock・最終評価 |
| 4 独立検証 | test_independent_v4.py | 旧ケース混入、偽装artifact、標準化、handoff/resume、heldout分離、累積fit無しを独立確認 |
| 親 | __init__.py、config.py、contracts.py、pipeline.py、configs、run_blockwise.sh、run_brent_raid.sh、test_parent_v4.py、本説明書 | 新schema/namespace、累積経路禁止、共通APIレビュー、限定統合87単体・静的検査・保全確認 |

変更一覧とSHAは_checks/blockwise_v4/change_manifest.json。担当メモはimplementation_notes/v4_01_block_data.md〜v4_04_independent.mdです。親は担当の自己申告だけで完成と判断せず、共通API・評価戻り値・保存形式・scaler指紋・引継ぎ・限定単体を統合確認しました。

## 現在blockしか学習へ入れない仕組み

BlockCatalogViewは初回では現在block/gen0、追加学習では現在block/gen0＋1だけをSQLで列挙します。Datasetはこのviewを必須とし、全train catalogを直接渡すと拒否します。block_idを書き換えた旧artifactもcanonical metadataと比較し、基底の配列読込前に拒否します。cacheは既存の少数case方式、履歴を全サンプル分展開しません。

初回1epochは現在2,000ケースの有効な教師判断行だけ（最大24万行）。追加学習1epochは同じケースの初回＋DAgger判断行だけ（最大48万行）。各epochでその段階の有効行を一巡します。別ブロックのサンプルを混ぜません。

収集済み20万ケースを要求する旧pipeline.train/dagger/evaluate入口はv4で明示停止。CLIはtrain/dagger/collect/run-blockに--blockを必須化しています。新run-allはブロック反復を使います。

## モデル・標準化・validation・再開

最初のtrain-00000/初回gen0だけから標準化を計算し、全後続段階で固定します。validation/testや後のブロックから再計算しません。source block/phase/generation/data fingerprintと全scaler JSON指紋を保存します。最初の2,000ケースによる統計の偏りは残り得ますが、途中で入力尺度を変えて前の重みの意味を変えることはありません。

前blockのpost best→次blockのinitial、同blockのinitial best→同blockのpostだけを許可します。重みとoptimizerは**同じbest snapshot**から継承します。別のblock/phaseや旧checkpointの流用は拒否。Mamba構造、入力特徴、線形の符号付き絶対S、Brent、50秒BLOCK、物理、混合損失、alpha式/e0=1000m、S尺度1/位置尺度1000mは維持しました。

各phaseの学習条件は現行のbatch64/最大100epoch/patience10のままです。前に提案した「短い更新＋過去サンプル復習」の方式は採用していません。早期停止で実際のepoch数はblockごとに変わるため、全ケースが数値的に等しい影響を持つ保証ではありません。

validation100ケースは最初に生成し、各学習epoch後にeval/no_gradの実閉ループ位置RMSE[m]でbestを選択します。test100ケースは最後に生成・評価し、学習/標準化/モデル選択に使いません。最後のモデルはtrain-00099/post_daggerのbestで、過去モデルへ戻して全件学習する工程はありません。

モデルはmodels/blocks/<block>/{initial,post_dagger}/にbest/last/scaler/phase_summaryを分けます。phase_summaryは設定・source・best/last/scaler SHA・前段モデルの由来を検査。完了phaseは再開時に検証して再利用し、再学習しません。phase欠損/改ざん/異phase/異sourceを黙って再学習で補いません。所有lockは自動解除せず保全します。

lastによる再開は既存どおり完了epoch単位です。未commit epochはその前のモデル/optimizer/RNG/sampler状態へ戻して再実行します。途中cursorだけを進めません。

## 保存先・維持条件

RAID専用root: /mnt/raid5data/ai_kidou_yosoku。
新namespace: /mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/blockwise_dagger_v4。
新run: 同namespace/runs/production_200000_100_100_blockwise。

NRL共通参照/episode/教師応答/DAgger/catalog/生成journal/学習checkpoint/一時cache/logはこのnamespaceへ直接保存。2,000ケース処理ごとのデータ削除・archive登録・質問はありません。未マウント時の通常ディスクfallbackもありません。

train200000/validation100/test100、日時・軌道分布・seed・split・force/単位/時刻・精度は維持。ケースメタ情報の抽選と一覧保存は最初に全200200件を行いますが、軌道・教師データはtrainを2,000ケースずつ生成します。全trainの教師が揃うまで学習を待つ仕組みではありません。

初回DTM軌道はS=1、DAggerはそのblockのinitial best policy。候補Sで走行状態を上書きせず、教師/位置応答はtrainだけ。位置項は保存した同状態の応答PCHIPの近似勾配であり、実Fortranの厳密微分ではありません。補間範囲外はSをclipせず停止する既存方針を維持します。

データを全て保存するため、データ主配列はv3と同じ非圧縮換算で整理後約219.53GiB/生成journal保持時約439.06GiBです。教師監査/status/由来/SQLite/モデル200phase/評価/一時領域は別途未測定。学習対象をblockだけにしてもディスク総保管量が自動で減るものではありません。新v4 runの本番実測は0bytesです。

Fortranのソース自体はv3から変更していません。既定の実行スクリプトではv4のRAID配下へ専用ビルドを作り、旧ビルドを上書きしません。依存ライブラリ追加・sudo・環境作り直しは不要です。既存のNumPy/PyTorch/公式Mamba2/CUDA/Fortran/Linux NAIF環境を前提にします。

## 限定検査と保全

2026-12-09の最終確認:

- 新規5単体ファイル **87 passed in0.63s**（親13、data24、AI22、順序15、独立13）。人工metadata/配列/保存・再開/helper/ASTのみ。実stage/process/native/fit/optimizerstep/E2Eを禁止するguard付き。旧全test一式は実行していません。
- Python75ファイルAST構文、39module import、設定・inspect・CLI/helper4種help、2本のbash構文。
- import/config確認中はRNG/実stage/転送/整理/runtime mkdir入口を禁止し、新RAIDrun/buildを作成していません。
- v3参照元387件、元mamba2_DAgger_1の保護対象373件、mamba2_2参照元63件のSHA一致。物理・特徴・損失・ケース乱数・native等318件は隔離側もv3とSHA一致。
- 本番ケース抽選/軌道計算/教師生成/学習/DAgger/eval/全工程、実データコピー移動削除、ジョブ停止再起動は行っていません。今回RAID実probeも再実行していません。

前回の最終コマンドは自動承認レビューが利用上限で実行できず未実施でした。今回通常の承認経路で再開し、87件の統合検査と上記静的検査が完了しています。

**実機未確認:** Fortranコンパイル/実軌道の数値一致、GPU学習、実データでのphase継承・再開、忘却・順序依存・最終精度、PCHIP範囲外頻度、実時間/本番容量/圧縮率。過去ブロックの再学習は防ぎますが、忘却や後半ブロックへの偏りがなくなる保証ではありません。

検査証拠: _checks/blockwise_v4/{source_before.json,static_final.json,unit_results.xml,unit_results.json,capacity_final.json,change_manifest.json}。後日実行するコマンドはV4_RUN_LATER.md。今回それらの実処理は起動していません。
