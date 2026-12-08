# 04 評価・保存検証・独立静的レビュー

## 実装範囲

担当4は `orbit_policy/rollout.py`, `evaluation.py`, `metrics.py`, `verify_saved.py`, `tests/units/test_evaluation.py` を実装した。親統合後の再レビューではコードを読み取るだけとし、本記録のみ作成した。`../mamba2_2` は編集していない。

`API_CONTRACT.md` の共通APIに従う。6000 TCG秒、位置サンプル1秒、制御・特徴量50秒、60×19履歴、repeat-initial補完を分離した。Sは符号付き絶対値で、線形出力をそのまま50秒保持する。教師探索・最適定数S比較は評価から追加しない。

## rolloutと時間境界

- 判断は0,50,...,5950秒の120回。6000秒には状態・特徴量を記録するが、Sを生成しない。
- dense states/referenceは6001行、featuresは121行、decision_times/applied_Sは120行。history_valid_points/history_padded_pointsも121行を保存する。
- `history_window`には秒数ではなくfeature行番号 `t//50` を渡す。各判断には現在行を含む60行だけを渡す。
- nativeには各区間の実DTM状態を渡す。reference状態へのリセット、教師候補状態の採用、候補auditの流用はない。
- `propagate_interval(..., sample_interval_sec=1)` の50個のendpointを保持する。同じSを50秒間適用し、endpointのDTM観測を取得してから区間全体をcommitする。
- 伝播またはendpoint観測の失敗では直前のcommit済み50秒境界までを返す。有限でないS・状態は失敗として記録し、clippingは行わない。
- 保存再開はschema、case、config、reference、native、policy identity、内容checksumを確認する。checkpointに実状態・全feature prefix・applied S・auditを持つ。親統合によりprocess-local resource stat/cacheは安定config識別から除外された。
- evaluation roleを明記し、train splitの評価traceもteacher_*を一切持たない。追加世代の非train rolloutは評価roleに限って許可される。

## validationと標準評価

`validate_policy(config, case_store, catalog, policy, output=None, opener=None)` は永続CaseStoreのvalidation splitだけを走査し、gen0 baseline episodeのreferenceを使用する。既定でvalidation traceは保存しない。case単位の配列を解放しながら十分統計量を逐次集計する。返却する `validation_position_rmse_m` は全validationのdense位置二乗誤差をpoolした3D RMSE[m]であり、case RMSEの単純平均ではない。失敗または件数不足ではselection metricをNoneにし、failuresを返す。

親・AI担当の接続を静的確認した。epoch内validationには現在重みのRawPolicyが渡される。RawPolicyとcallerはeval/no_gradを使用し、validation内にoptimizer更新はない。選択にtestは使わず、best選択量はvalidation位置RMSE[m]だけである。

`evaluate(config, case_store, catalog, summary, generation)` はuncorrected_dtmとmamba2だけを比較する。S=1 baselineは既存gen0 episodeを再利用し、現policyは自分の実状態から独立に進める。世代間で同じCaseStoreとreferenceを用いる。`include_training=True` の既定を維持する。世代・split・case別にpolicy traceとmetricsを保存し、集計側はcase配列を蓄積しない。baseline読み込みはcatalog complete status、ファイルSHA、case/split/gen0/initial_s1、duration、resource identityを照合する。

## 位置指標とstartup区分

誤差はprediction minus NRL reference、GCRF SI[m,m/s]。RTNは同時刻reference位置・角運動量から構成する。位置3D RMSE、最大3D誤差、XYZ/RTN各成分RMSE、S符号件数・範囲、失敗、時間、baseline比較改善率を記録する。t=0は位置指標から除く。

startupはdense endpoint t=1..2950、full_historyはt=2951..6000。最初に60個の有効featureが揃う判断は2950秒であり、そのSの最初の作用endpointは2951秒である。途中失敗prefixは明示し、全期間と同一coverageでない改善率は出さない。poolは二乗誤差和・点数・最大値を逐次更新し、全体と両区分を分ける。

## 保存結果の検証能力と限界

`verify_episode` は新schema、dense/control/feature整合、履歴補完、実際のprevious Sを検査する。run単位の `verify` はcollectionの教師auditと保存evaluation metricのdense3D/RTN再計算を扱う。teacherモジュールもnativeセッションも呼ばない。教師候補の全dense軌道は保存していないため、確認できるのは記録された試行候補の数値最小値・選択S・label・actual S・history対応までである。候補physics/objectiveを独立再計算したとは報告しない。出力reportは明示した場合だけ保存する。

## 制限付き単体確認

専用test_evaluation.py全文と共通conftestを実行前に確認し、その内容を親へ報告した。実行したのは専用8単体のみ。100秒fake rolloutの二つの50秒区間、負/零/正S、endpointで推論しないこと、現在DTM観測、実状態の継続、50秒prefix保存再開、identity不一致拒否、伝播/観測失敗のcommit境界、S制限拒否、NaN失敗、4行人工配列の2950/2951境界、SSE poolと失敗coverage、validation split/教師import不在のAST確認を扱う。

既存Linuxvenvを使い、`PYTHONDONTWRITEBYTECODE=1`, `python -B`, pytest cacheprovider無効で当該fileのみ実行した。結果は **8 passed in 0.14s**。一時ファイルは新projectの `_checks/tmp` のみで、試験終了後に専用一時directoryを削除した。共通guardは実process/native/stage entryを即失敗させる。

実ケース抽選、Fortran、build、GPU、収集・学習・validation/evaluation job、本番、全工程、E2E（模擬含む）は実行していない。再開後の独立レビューでも追加テストは実行していない。親から報告された統合75限定units、48 AST、27 module imports/config/helpの結果は本担当が再実行した結果ではない。

## 独立静的レビュー 2026-12-02

確認した範囲：親pipeline/config/contractと評価API、世代のpolicy_result接続、case-store coverage identity照合、gen0 baseline SHA/status、学習内validation、teacher train-only import、旧finite-difference損失呼出し不在、線形S head、loss Aのdetached prestate重み、native owned-work cleanup、保存パスguard。Sの符号制限・固定範囲やNRL状態へのresetは見つからなかった。モデル内部のsoftplusはMambaのdtに使われ、出力Sの制限ではない。lossのclampは承認済み位置sample weight上限でありSには適用されない。

親へ次の修正候補を報告した。本記録作成時点では親の最終修正・再確認を待つため、解決済みとは記載しない。

1. **評価metric streamの再開重複**：`evaluation.evaluate` のRecordWriterは既存case_metrics.jsonl.gzへappendする。同世代再評価で同caseの行が重複し、上書きaggregate_metricsとの件数が不一致になる。再構築するstreamなら明示truncate/新規commitが必要。
2. **S統計のoverflow**：`scale_statistics` の任意項目sum_S/sum_squared_Sは、有限だが非常に大きいSでinfになりJSON保存を拒否する。無制限Sの契約に対し、counts/min/maxに限定するか、overflowを指標の未定義として明示する必要がある。
3. **空run・欠損教師auditの誤った検証成功**：run単位verifyは空directoryでもverified=Trueを返し、train candidates fileの欠損も0件で通る。run/config/catalog/storeの存在と期待coverageを確認し、trainのcommit済み区間にauditがなければエラーまたはverified=Falseが必要。個別verify_episodeのpartial-prefix検証とは区別する。
4. **再開時の時間・native call数消失**：rolloutの保存prefixからの再開でperformanceが新session・今回呼出し分だけに置換される。完了checkpointの再利用ではほぼ0の時間が6000秒生成コストとして再保存される。軌道生成の累計performanceと今回restore/IO時間を分ける必要がある。

これらは静的読取りからの指摘であり、実job/E2E再現はしていない。担当4は再開後に実装コードを編集していない。

## 親修正後の読み取り再レビュー 2026-12-02

前節の4点に対する親の修正を読み取りで確認した。評価metric streamはuuid一時fileに全caseを再構築してからatomic replaceし、中断時は旧canonical streamを保持する。Sの和・二乗和はoverflow時にNoneと個別flagを保存し、counts/min/maxを維持する。Accumulatorもこの未定義状態を引き継ぐ。run単位verifyはconfig schema、CaseStore/catalog、collection case/path/SHA、present generationごとの件数を確認し、空run・欠損train候補auditを拒否する。rolloutとcollectionは保存performanceを引き継いだ累計値を記録し、完了checkpoint再利用では元の生成コストと今回restore時間を分ける。したがって前節4点は親による対処を静的確認済みとする。

親が追加した小単体5件のソースも読み取った。metricstreamの再構築・中断保持、大きな有限Sの統計保存、rollout累計コストとcompleted restore、空run/欠損audit拒否、位置距離overflowの明示失敗を扱う。担当4はこれらも統合81単体も実行していない。親による限定単体実行結果は親の最終報告を参照する。

さらに静的な境界条件として次の2点を親へ伝えた。本追記時点の修正状態は未確認であり、主4指摘の再レビュー結果とは区別する。

- verifyはstore.completeを確認するが、store.counts/store.countをconfigの固定split数と直接照合していない。余分なCaseStore行がある場合、episode/catalogがconfig期待数の部分集合でもverified=Trueになり得る。validate_case_storeを使用するか、件数を直接照合すると明確になる。
- trajectory_errorsの距離overflowは明示失敗になるが、_summaryの時間方向SSE和とAccumulatorのSSE和はoverflow guardの外にある。各pointの誤差・距離が有限でも総和はinfになり得る。平方・加算のerrstateまたはfinite検査でcase単位の明示数値失敗として扱い、保存段階のJSON拒否を避けるのが適切である。

本再レビューもread-onlyであり、実装コード・既存結果を変更せず、本追記だけを行った。テスト・実stage・E2Eは実行していない。


## Parent final integration — 2026-12-02

All four review issues were corrected and covered by restricted helper units.
Canonical metrics use a UUID temporary stream and atomic replacement, so reruns
never append duplicate records. Optional S sums that overflow are None with
explicit flags; finite applied S and count/min/max remain unmodified. Rollout
and collection costs are cumulative across prefix restores; a completed rollout
restore retains the original trajectory cost and reports invocation time apart.
Offline verify requires current schema, fixed case plan/counts, matching catalog
SHA/case/path and train candidate audits. Empty/no data is rejected; partial
coverage is never verified=True. Cases use validate_case_store, whose API and
all other local from-import names were checked without entering any job.
Time/case position-SSE overflow is detected explicitly before corrupting pooled
statistics. The parent integrated selected suite passed **85 units in1.59s**.
No native/GPU/scientific job or E2E was executed. Real physics, GPU Mamba2 and
full closed-loop accuracy remain unverified. See CHECK_RESULTS.md.
