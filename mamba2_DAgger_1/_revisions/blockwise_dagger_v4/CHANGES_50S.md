> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

> 2026-12-07：以下はstorage-v1の過去の契約・検査記録です。現在の保存仕様はSTORAGE_V2_CONTRACT.md、変更と限定79単体の結果はSTORAGE_V2_REPORT.md、操作手順はSTORAGE_V2_GUIDE.mdを参照してください。過去の85件等を今回再実行した意味ではありません。

# 変更・統合報告（2026-12-02）

## 対象と保全

参照元 ../mamba2_2 は読み取り専用。新規 mamba2_DAgger_1 のみに編集・検査出力を限定しました。開始時に対象ディレクトリが存在しないことを確認して新設しています。適用範囲のAGENTS.mdは見つかりませんでした。元のコード63ファイルは開始時SHAと最終SHAが一致し、既存runsの2フォルダーも維持されています。既存ジョブへの停止・再起動操作はありません。

参照元source/inputが空だったため、mamba2_3に残る旧mamba2_2参照SHA記録に一致するローカルバックアップ297ファイルを新実装側だけへ復元しました。SHA一致の由来一覧は _checks/physical_restore.json。今回はFortran物理式や橋渡しF90を変更せず、旧ビルド生成物も流用していません。

## 担当とファイル

親が最初にAPI_CONTRACT.mdでschema、SI単位、TCG grid、履歴row index、split別形式、担当ファイルを固定しました。4専門担当は所有ファイルを分け、同時実行枠に応じ4人目を後から開始しました。

| 担当 | 主な変更ファイル | 変更理由 |
|---|---|---|
| 1 Fortran接続 | orbit_policy/native.py、history_mlp/simulator.py、tests/units/test_native.py | 同じSを50秒保持、候補の開始状態復元、NRL名、読み取り専用資源、所有作業だけの終了後回収 |
| 2 ケース・教師 | orbit_policy/cases.py、preflight.py、search.py、teacher.py、collection.py、tests/units/test_collection.py | 20万/100/100、固定splitとRNG再開、train限定の無固定範囲探索、S1実走行と教師分離、ケース単位再開 |
| 3 AI・学習 | orbit_policy/features.py、datasets.py、models.py、losses.py、ml.py、tests/units/test_learning.py | 50秒間隔60×19、train逐次標準化、遅延読込、教師Sの自動微分、best/last、凍結前世代継承 |
| 4 評価・独立検査 | orbit_policy/rollout.py、evaluation.py、metrics.py、verify_saved.py、tests/units/test_evaluation.py | 自身の状態でS50保持、1Hz評価、RTN、開始/全履歴成績、教師なし評価、保存監査、独立レビュー |
| 親 統合 | orbit_policy/config.py、__init__.py、__main__.py、contracts.py、timing.py、io.py、storage.py、resources.py、pipeline.py、capacity.py、central_drag.py | 共通API、出力先境界、新形式・所有・ハッシュ、段階別CLI、資源由来、見積式と統合 |
| 親 設定・手順・検査 | configs/production_50s.json、mock_unit.json、loss_A_template.json、scripts/prepare_run.py、build_native_50s.py、estimate_capacity.py、tests/units/conftest.py、test_contracts.py、ルート説明書 | 新条件を明示、実工程の--execute、既存環境利用、入口trapと独立契約検査 |

元の一括実行・FD検査等の旧入口は reference_legacy/*.txt へ参考保管し、通常import/CLIから外しました。依存関係一覧は従来どおりで、追加ライブラリ・インストールはありません。SQLite/gzip等は標準ライブラリを使います。完全なファイル分類は _checks/change_manifest.json に保存します。

## 親のレビューと修正

自己申告だけで完了にせず、各実装とテスト内容を読んで統合単体を実行しました。次の不整合を修正しています。

- 進捗名collecting→running、未完了lookupを完了NPZ扱いしない。完了ファイルと世代0基準はSHA照合→読込の順。
- 保存物のreceipt、既存lock保持、元例外の保持、mkdir前の出力先検査。破損を黙って上書きしない。
- process-local stat cacheを再開fingerprintから除外。安定した内容SHAとケース由来は維持。
- evaluationへtraining_summaryそのものではなくpolicy_resultを渡す。データ範囲報告を同じ固定CaseStoreへ結び付ける。
- 初回trainの標準化入力もcatalog SHA照合。設定のbatch_sizeをケース保存へ接続。
- 固定CaseStoreの件数・由来を照合するvalidate_case_storeを統合し、通常実行で使う内部from-import全名称を静的に照合。
- 位置SSEの時間方向・ケース方向の加算も数値異常を明示し、case集計失敗時に既存統計を壊さない。
- 独立担当からの指摘4件：評価log重複、巨大な有限Sの統計overflow、空/欠損保存の検証成功、再開時の計算時間消失を修正し、追加の限定単体で確認。

## train限定教師の保証

collectionのtrain分岐でだけteacherをimportし、teacher.label_intervalでもsplit=trainを再検査します。generation>0の収集はtrain＋固定policy以外を拒否します。非trainにはteacher_*を保存せず、候補ファイルがあれば拒否します。IOとDatasetにも別ガードがあります。validation/evaluation/rolloutからteacher/search/collectionはimportしません。標準評価は未補正DTM＋Mamba-2だけです。

S=1の実適用、policyの実適用S、探索教師S*は別です。候補終点はどちらの実走行にも採用しません。全50秒内の位置誤差集計は教師の数値比較用で、固定されたS許容区間はありません。失敗・未識別・予算終了を区別して記録します。

## 学習の確定範囲

ユーザー確認によりA方式を採用し、仮値も反映済みです。位置誤差は出力前のサンプル重み、勾配は教師Sとの差だけです。Bの位置項から直接の勾配は実装していません。学習中のS,S+h,S-hによる3伝播、旧position_loss oracleは通常経路から除去しました。旧h/deltaは回帰設定へ流用しません。

初回trainのみの標準化を固定し、追加世代は前世代bestから始めます。validationはeval/no_gradの現policyで位置RMSEを測り、bestを更新。悪化epochも現在重みを続け、lastのoptimizer/RNG等で再開します。testの教師・標準化・学習・モデル選択への利用はありません。

本番の仮値の妥当性、探索予算の十分さ、実機性能・データ全域の利用可能性は未検証です。今後validationを使って検討してください。今回の検査結果は CHECK_RESULTS.md、後日のコマンドは RUN_LATER.md に分けています。
