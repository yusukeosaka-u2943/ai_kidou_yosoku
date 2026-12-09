> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

# 保存容量対策 v2：変更・検査報告

2026-12-07。変更先は mamba2_DAgger_1 のみです。親が共通schema/API/所有範囲を先に固定し、専門担当4名の実装をレビューして統合しました。適用されるAGENTS.mdは対象・参照元の親階層と作業コード配下では見つかりませんでした。

今回実行したのはコード改修、読み取り、構文/import/config/helpと、事前に内容を確認した人工配列・mockの限定単体だけです。本番ケース抽選、実Fortran、教師探索、学習、DAgger収集、閉ループ評価、ビルド、全工程/E2E、実データのコピー・移動・削除、既存ジョブ停止・再起動は行っていません。

## 担当・変更ファイル・統合

| 担当 | 変更・追加ファイル | 内容・親の統合確認 |
|---|---|---|
| 1 保存形式・NRL | orbit_policy/reference_store.py (追加), io.py, storage.py; tests/units/test_shared_storage.py (追加) | 同一ケースのNRLを1個の不変artifactへ。episodeから配列を除きID/SHA参照。catalogも場所と内容を分離。親が時刻の可逆grid表現、厳密な教師監査とarchive読込を統合 |
| 2 checkpoint | orbit_policy/checkpoints.py (追加), collection.py; tests/units/test_checkpoints_v2.py (追加) | 追記journal、検証prefix再開、完了生成journalだけのdry-run整理。親がlock下再検証、可変長監査文字列、archive上完成物の再利用を統合 |
| 3 ブロック・読込 | orbit_policy/artifacts.py, blocks.py (追加), cases.py, datasets.py, features.py, ml.py; tests/units/test_blocks_v2.py (追加) | 2,000件配置、primary参照、明示退避、全世代trainの遅延読込、sampler再開。親が有界SHA検証cacheとNRL欠損確認、既存退避コピーの再利用を統合 |
| 4 独立検査・容量 | orbit_policy/storage_audit.py (追加), capacity.py, scripts/estimate_capacity.py; tests/units/test_storage_audit.py (追加) | 実測/設計/人工圧縮/未測定を分離、保存先別空き容量、独立読取レビュー。親の修正を再レビュー |
| 親 共通・CLI・評価統合 | orbit_policy/__init__.py, config.py, pipeline.py, __main__.py, rollout.py, evaluation.py, verify_saved.py, storage_cli.py (追加) | 新schema、新出力先、block収集、archive ID解決、評価用保存物の別role、容量事前検査。通常工程で新形式を使うよう統合 |
| 親 設定・検査 | configs/production_50s.json, mock_unit.json, loss_A_template.json; tests/units/conftest.py, test_contracts.py, test_collection.py, test_evaluation.py; test_storage_integration.py (追加) | 保存設定と旧人工fixtureのAPIを整合、実計算禁止ガード、統合補助単体。旧collection/evaluationの実行経路を含むテスト一式は走らせていない |
| 親 説明書 | STORAGE_V2_CONTRACT.md, STORAGE_V2_GUIDE.md, STORAGE_V2_REPORT.md, CAPACITY.md, README.md, RUN_LATER.md, API_CONTRACT.md, CHECK_RESULTS.md, CHANGES_50S.md | 現行v2手順と過去のv1検査を明確に分離。全ファイルSHA差分は_checks/storage_v2_20261207/change_manifest.json |

担当1/2の作業途中コードは親が引き継いでレビュー・修正・単体確認しています。専門担当の自己申告だけで完成と判断していません。担当メモはimplementation_notes/storage01.md〜storage04.mdです。

## 保存構造と重複除去

新データschema: orbit-policy-dagger-6000s-step50-history60x19-storage-v2。
保存schema: orbit-artifacts-shared-nrl-v2。
出力: runs/dagger50_200000_100_100_storage_v2。今回はこの出力ディレクトリを作成していません。

- cases.sqlite3: seed・全抽選結果・固定splitとsplit内順序。
- artifacts.sqlite3: 不変artifact ID/内容SHA/sizeと、名前付きroot＋相対位置。absolute pathを科学的データIDにしない。
- episode_catalog.sqlite3: ケース・世代・完了状態とepisode/reference ID。
- blocks/train-00000〜train-00099: 各2,000ケース。validation/testは別ブロック。
- 各block/references: ケースごとにNRLの全6成分・6,001時刻を1回。世代0とDAggerで同じIDを利用。
- 各block/generations/000,001: DTM状態/特徴/実適用S/教師S等のepisode。NRL ndarrayを再保存しない。trainだけ教師監査。
- models/000,001: 学習best/last/scaler。生成journalとは別。

同一性はcase/日時/初期状態/TCG/GCRF/SI/全保存時刻/NRLモデル/物理・外部データ由来/schema/内容SHAで検証します。同一条件・同一内容だけを共通化し、NRLがない・壊れた・別ケースなら明示停止します。全int64時刻列は必須の可逆grid表現と復元配列hashを保持し、1Hzや精度を変えません。float64のdowncastも行いません。

重複を除いたのはepisode内NRL、各commitでの全prefix再複製、世代間NRL再保存です。候補軌道全体は元から保存されておらず、その削減を成果に含めません。

## 再開と整理条件

生成journalはheader.json/frames.dat/checkpoint.jsonの3ファイル。50秒の追加分だけをframed可逆圧縮packへ追記し、fsync後にcursorをatomic commitします。現在DTM時刻/状態/前回S、検証prefixの長さ/offset/size/SHA、履歴復元情報、RNG、収集モデル・設定・外部データID、未commit末尾を識別します。NRLはdescriptorだけです。

未commit末尾を完成状態として採用しません。同じ所有journalの確定prefixを検証してから回復します。初回cursor前の不完全初期化・保全lockは自動で消さず停止します。

整理は完成episode/catalog、時刻/行数/array hash、train教師監査、NRL解決、journalなしの次工程読込が一致してから可能です。dry-runは対象パス・理由・削減bytesを出し、execute時もcase所有lock下で再検証します。対象は新形式生成journalだけで、episode/NRL/監査/学習best-last/他プロジェクトを巻き込みません。評価journalは別管理です。今回executeしたのは_checks/tmp下の人工fixtureだけです。

## 退避・全train読込・再開

ユーザーが指定した名前付きarchiveだけを利用します。未指定なら選びません。封印済みblockをコピー→size/SHA検証→primary参照を一括切替→新参照で読込確認の順で退避します。失敗時は原本を残し、primary切替後の失敗は旧参照へ戻します。元の作業コピーは自動削除せず整理可能リストへ出します。このためコピーだけでは作業領域の空きは増えません。長期保存先と元コピー整理計画は別途必要です。

archiveを失った場合に残存する旧workコピーへ黙ってfallbackしません。mount場所の変更はrebind-rootで全primaryのsize/SHAを検証後に更新します。

全初回train＋全追加trainはcatalog参照で保持し、全100ブロックを回って1epochです。2ケースLRU/先読み0で必要なcase/mini-batchだけ読込み、60×19履歴を全サンプル分展開しません。block切替でモデル/optimizer/scalerを初期化しません。標準化は初回trainの固定値です。validation/testは学習・追加学習に入りません。

samplerのshuffle/順序/cursor/RNGはモデル・optimizerと同じlast checkpointのepoch commitへ保存します。epoch途中の中断は未commit重みを捨てlastへ戻し、同じepochを同じ順で再実行します。cursorだけ先へ進める方式ではありません。収集は--block可能ですがtrainは--blockを受け付けず全世代・全ブロックが必要です。

## 教師記録と損失

full記録が既定です。明示的なauditモードでは候補ごとの詳細目的値・終点auditを省けますが、case/世代/時刻/開始状態・履歴指紋/探索設定・決定性/予算/採用S・値/試行S/停止・失敗要約/NRL・物理由来を残します。省略項目と再現に必要な情報も保存し、verifyは省略した候補詳細を確認済みと扱いません。逐次JSONLとgzip可逆圧縮です。

今回の損失は既存Aのままです。注釈の混合損失と動的alpha式は検討案で、今回導入していません。位置値をTensorに足しただけでFortranから勾配が流れるとは扱いません。S回帰/重みの既存仮値、探索目的・予算・収束判定、AIの符号付き絶対S、train限定教師、学習中FD3伝播不使用を維持しています。

## 容量の区別

| 種別 | 結果・前提 |
|---|---|
| 現在の本番実測 | 0bytes。生成済みproduction outputなし |
| 旧形式の非圧縮設計 | 初回＋DAgger1回＋完了checkpoint等、約537.13GiB |
| 新形式のNRL | 約53.70GiB |
| 新形式の初回episode | 約67.21GiB |
| 新形式のDAgger1回episode | 約67.14GiB |
| 新形式・生成journal整理後 | 主配列約188.06GiB |
| 新形式・生成journal保持中 | 主配列約376.12GiB |
| 人工fixture圧縮 | 101×6 float64ゼロ配列4848bytes→NPZ242bytes。実軌道へ外挿しない |
| 未測定 | 教師status/監査/由来/SQLite/pack cursor・RNG/割当/学習best-last/評価/一時コピー/本番圧縮率 |

全件初回生成の現行事前検査はjournal保持とatomic書込み・1GiB reserveを含め既知分260,763,740,032bytes（約242.85GiB）を要求しました。検査時の当該保存先空きは86,525,366,272bytes（約80.58GiB）で、不足174,238,373,760bytes（約162.27GiB）です。これは主配列の保守的な設計判定で、全実験の最終実容量ではありません。

人工的な80GiB freeを与えた試験でも全件はinsufficientでした。2,000-case単位の既知数値分は約3.44GiB（reserve含む）として許可されますが、全trainの保管保証ではありません。未指定archiveの空きや未測定圧縮率を加算せず、不足時exit2で停止します。他データ削除・精度/時間分解能変更・古いtrain除外はしません。詳しい式と内訳はCAPACITY.mdとcapacity_final.jsonです。

## 検査結果と保全

- 静的: Python59ファイルAST構文、33module import、設定・CLI inspect/help。import/config中はRNG/実stage/process/transfer/cleanup入口をtrap。出力ディレクトリ生成なし。
- 限定単体: 選択した6ファイル、79 passed in 1.87s。JUnitは_checks/storage_v2_20261207/unit_results.xml。実軌道/学習/E2Eは実行しないguard付き。
- 内容: 同一NRL世代共有、欠損/hash不一致、work/明示archive移動、未commit prefix、整理資格/再検証/整理後Dataset、2,000境界、全block/全generation巡回、sampler再開、固定scaler、split分離、容量不足と原本保持、旧形式拒否、float64/int64精度、同じ4ケース人工抽選と旧RNG規約、物理/特徴式AST不変。
- 参照元の保護対象63ファイルSHA一致。復元物理ソース297ファイルSHA一致。loss/model/search/teacher/native/space_weather/central_drag/timingは改修前SHA一致。参照元既存runsの2フォルダー維持。既存ジョブへの操作なし。
- 旧v1データ/モデルは新形式の通常経路で拒否。必要時は明示的なread-only legacy readerのみ。旧成果物・人工保存fixtureの大量移行/削除なし。

記録: _checks/storage_v2_20261207/static_final.json, preservation_final.json, capacity_final.json, unit_results.xml, unit_results.json, change_manifest.json。コード改修前snapshotは同baselineにあり、実データのコピーではありません。

## 未確認・後日用コマンド

実Fortran、CUDA/Mamba学習、閉ループ精度、実データでの大規模I/O・圧縮率/容量/速度、実際のarchive障害や全200,200ケースの本番規模は未確認です。これは限定検査でエラーがなかった報告で、本番動作確認済みではありません。件数は本仕様どおり合計200,200ケースです。

既存仮想環境を有効化し、まず下記の読み取り専用確認を行えます。

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1"
python -B -m orbit_policy inspect --config configs/production_50s.json
python -B -m orbit_policy.storage_cli audit --config configs/production_50s.json
python -B -m orbit_policy.storage_cli space-check --config configs/production_50s.json
python -B -m orbit_policy.storage_cli space-check --config configs/production_50s.json --block train-00000
python -B -m orbit_policy.storage_cli cleanup --config configs/production_50s.json --block train-00000
```

cleanupは初回plan後の完成データに対するdry-runです。まだplanしていない現状では、case manifestがない旨を明示して停止します。Python名がない場合も既存環境のsys.executableを取得する方法をSTORAGE_V2_GUIDE.mdに記載しています。

plan/collect/cleanup execute/archive/train/DAgger/evaluateの後日手順、ユーザー指定ARCHIVE_DIR、rebind-root、再ビルド要否はSTORAGE_V2_GUIDE.mdに記載しました。全工程一括実行コマンドは今回実行していません。保存層だけの改修を理由とするFortran再ビルド・追加依存インストールは不要です（既存環境と物理ビルドが未準備の場合は従来の準備が別途必要）。
