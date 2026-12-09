> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

> 2026-12-07：以下はstorage-v1の過去の契約・検査記録です。現在の保存仕様はSTORAGE_V2_CONTRACT.md、変更と限定79単体の結果はSTORAGE_V2_REPORT.md、操作手順はSTORAGE_V2_GUIDE.mdを参照してください。過去の85件等を今回再実行した意味ではありません。

# 今回の検査結果

2026-12-02。確認した範囲でエラーなし。これは本番動作確認済みという意味ではありません。

## 静的検査

- Python48ファイルのAST構文検査。
- orbit_policyの27moduleをimport。process・ケースRNG・実stage入口を禁止した状態で設定読込/CLI inspect/helpも確認。
- production設定：train200000/validation100/test100、6000秒、120判断、最後5950秒、履歴60×19、2950秒幅、S50保持、位置サンプル1秒。
- A方式と仮値MSE/s_scale1/position_scale1m/power1/weightcap100を設定検査。
- 読み取り専用の参照元63ファイルSHA不変、復元297物理ソースSHA一致。元source/inputは空のまま。既存runsフォルダー維持。
- 新実装にruns/・build_dagger50_v1/は未作成。本番データ・モデル・ビルドは生成していない。

## 限定単体

内容を確認した tests/units の5ファイルだけを選び、既存Linux環境で実行。最終 **85 passed in 1.59s**。

- native25件：50秒保持、負/0/正、大きな有限S、0から非0、状態・時刻復元、所有作業の安全な回収、共有入力不変等。
- collection22件：4ケースの人工メタ情報fixture、RNG/保存再開、train限定教師、2区間の小さなfake関数、教師と実適用分離、receipt/lock/破損の補助関数等。
- learning12件：履歴・標準化・遅延Dataset、detach重み、CPUの小型Linearによる更新とbest/last再開、eval/no_grad、旧checkpoint拒否の契約等。
- evaluation15件：2区間のfake rollout、2950/2951境界、S50保持・終端判断なし、逐次RMSE、atomic集計log、巨大有限S統計overflow、累計時間の保持、空保存/教師監査欠損の拒否等。
- parent11件：本番件数・時刻規約、split形式・旧形式拒否、出力先、catalog再開、設定/資源の由来、見積式、CLIの起動拒否、学習のFD不在等。

実process、Fortran/session constructor、実stageをテストで即時失敗させています。人工fixture・CPU Linearは単体検査用です。Mamba-2の実学習、実validation、実評価、mock E2Eは実行していません。テストの一時ファイルはこの新実装の _checks/tmp のみです。旧テスト全体は実行していません。

実行コマンドと結果を _checks/unit_results.json、静的結果を _checks/static_import_config.json、保全結果を _checks/preservation_final.json へ保存します。

## 未確認

- Linux専用の新Fortranビルド、実Fortranの50秒保持・NRL/DTM物理値・座標/時刻/単位の実照合。
- 公式Mamba-2/CUDAの順逆伝播・GPU学習・メモリ・速度。
- 本番20万ケースの抽選/教師生成、全データの実際の範囲充足、探索予算での教師識別性。
- 実自己走行、追加学習、全100分の閉ループ精度、改善率、失敗率。
- 圧縮後の実保存容量、実計算時間、仮損失値の妥当性。

今回はビルド、依存インストール、環境変更、実データ生成、学習job、追加収集、validation/test job、本番一括、実/mock E2E、既存jobの停止再起動を行っていません。

## 保存再開の境界

50秒ごとにcommitし、同じ由来の完了物だけ再利用します。ファイル/receiptの更新間の強制停止、または既存lockが残る場合は、保存物を保持して明示停止します。破損を自動再生成する仕組みではありません。

保存済みverifyは、現在schema、固定ケース、catalog SHA、教師監査、保存位置指標を調べます。密な教師候補軌道は保管していないため、その物理再伝播・目的関数の独立再計算を行ったとは扱いません。空run・欠損train監査は成功にせず、全件未完了はverified=false/status=incompleteを返します。
