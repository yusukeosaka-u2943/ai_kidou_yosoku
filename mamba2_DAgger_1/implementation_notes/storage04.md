# 担当4：独立レビュー・容量監査（2026-12-07）

## 編集範囲と実行境界

所有ファイルのみ編集：orbit_policy/capacity.py、storage_audit.py、scripts/estimate_capacity.py、tests/units/test_storage_audit.py、および本書。参照元mamba2_2、物理式、数値配列精度、時刻・分割・乱数、S制約、損失・モデルを変更していない。

実データ生成・教師探索・Fortran・ビルド・GPU/学習・DAgger・閉ループ評価・実コピー/移動/削除・E2Eは実行していない。既存環境で内容確認済みの単独helperテストだけを実行した。

## 容量の証拠を分離

- 現在の本番実測：configured production outputが存在せず、実測0bytes。
- 旧形式の非圧縮主配列見積り：初回＋DAgger追加1回＋完了checkpointを保持して約537.133GiB。
- 共通NRL＋完了生成checkpoint整理後の主配列：約188.060GiB（NRL約53.7GiB、初回約67.2GiB、DAgger約67.1GiB）。
- 新形式でも生成journalをまだ整理しなければ、主配列だけで約376.120GiB。整理後の188GiBを、整理前の必要量として使わない。
- 小さな人工fixtureのみ：ゼロfloat64配列101×6＝4848bytesを含むNPZファイルが242bytes。比率は4.99%だが、ゼロ配列・ヘッダー込みのfixture測定であり、本番圧縮率へ外挿していない。
- 教師status/候補監査JSON、由来、SQLite、pack/cursor/RNG、filesystem割当、学習best/last、native一時出力の実容量は未測定として列挙。

測定と仮定のJSONは _checks/storage_v2_20261207/capacity_evidence.json に保存。80GiBは同evidenceでは人工的なfree-byte overrideであり、実機空き容量の測定値と偽っていない。

NRL保存コードの独立レビューで、各caseにint64時刻列を明示保存すると約8.95GiB追加になる点を発見した。親が必須time_encodingによるstart0/step1/count6001/dtypeint64の可逆表現と復元配列hash検証へ変更したため、元の1Hz列・精度を完全維持したまま主配列188GiB比較を維持する。gridのJSON bytesは未測定の別項目。

## APIと容量事前検査

capacity_report(config,fixture_root=None)は保存先ごと・保存物別・世代別のlogical file bytesを読み取る。退避先は設定または既に明示登録されたrootだけ。無関係な場所を選ばず、archiveはこのexperimentが登録したblock領域だけ調べる。symlink先の大容量共有入力は重複測定しない。byte測定はartifact内容の再計算や物理検証ではないことを明示。

check_capacity(config,purpose,block_id,generation,raise_on_insufficient,free_bytes_override)は、新規の既知数値配列、整理前journal、atomic書込み分とreserveを要求する。完了catalogの件数を差し引き、未完了prefixは保守的に見積もる。

全件collectの必要量を、未指定archiveや未測定圧縮率で減らさない。2,000-case blockの生成許可は全trainの保管可能性を保証しない。archive freeをwork freeへ無断で足したり配置したりしない。未指定の退避先は選ばない。

登録済みprimary archiveが消失している場合は、親ディレクトリに十分空きがあっても明示停止。未使用の明示archiveがまだ無い場合とは区別する。旧schemaの保存設定/catalog/registryは新形式として監査しない。不足時のCapacityErrorは必要量・不足先のreportを持ち、他データの削除・精度変更・不完全保存への切替はない。

sufficient_for_known_numeric_plan_onlyは既知数値領域についての判定で、whole_experiment_capacity_confirmedとfit_within_80GiB_certifiedはfalse。未測定の監査・モデル等を含む全体の適合保証ではない。

## 限定検査

- 4所有PythonファイルAST構文検査成功。
- scripts/estimate_capacity.py --help成功。実計算入口は呼んでいない。
- 専用helper最終 **13 passed in0.13s**。実native/process/stage・transfer/cleanup入口をtrap。
- 内訳：537/188設計計算、実測0の分離、人工80GiBの全件不足、block許可と全件保証の分離、100ブロック境界・split、archive無断合算拒否、保存物/世代のbyte内訳、人工NPZ圧縮の分離、reserve/一時重複、完了数差引、primary archive喪失、旧保存設定の拒否。
- 人工配列・inert bytes・一時SQLiteだけ。追加の大規模ケース抽選や保存物移動はない。

## 独立レビュー

ReferenceStoreの同一性・hash・ケース/物理由来、ArtifactStoreの明示root・copy/verify/primary切替/元データ保持、rebind時の全primary検証、block samplerの全train巡回とepoch commitのmodel/optimizer/RNG/cursor整合、生成checkpointのowned files限定整理を読み取った。

親へ追加指摘：Dataset cache hit時にはepisode primaryだけでなくshared NRL primaryの存在/sizeも再確認する必要がある。NRL単独欠損をLRU内で通す余地を避けるため。親が統合担当として対処する。

## 後日用の読み取りコマンド

    python -B scripts/estimate_capacity.py --config configs/production_50s.json
    python -B scripts/estimate_capacity.py --config configs/production_50s.json --audit
    python -B scripts/estimate_capacity.py --config configs/production_50s.json --check-space
    python -B scripts/estimate_capacity.py --config configs/production_50s.json --check-space --block train-00000

不足したspace-checkはexit2。上記は抽選・軌道伝播・学習・転送・削除を開始しない。圧縮後の本番容量・実機学習・実速度は未確認。


## 親の最終統合の独立再レビュー

親からの再レビュー依頼に対し、読み取りだけで確認した。追加試験、実stage、転送、削除は行っていない。

- shared NRLの時刻は必須のtime_encoding/grid/dtypeと復元int64配列hashで検証する。時刻分解能や値を変える暗黙補完ではない。
- Dataset cache hitでもepisodeとshared NRL双方のprimaryを解決する。ArtifactStoreの検証cacheは256件で有界、path/stat変更時はverify=Falseでも再SHAする。
- 完了生成checkpointの整理は共通の教師監査検査を通し、case所有lock下で再検証する。学習best/last等は対象外。
- 完成artifactのID検索、archive側primary、共通NRLを使うため、作業側の旧絶対pathを再生成の理由にしない。
- 親pipelineのcollect/train/DAgger/evaluateは容量事前検査を通し、block収集は全train学習の切り捨てを行わない。
- 不足時のCLI exit2を確認。容量判定は既知numeric+reserveだけであり、188GiB見積りを実測や80GiB適合証明へ置き換えていない。

この読取りの範囲で、新たなblocking欠落は見つからなかった。親が報告した統合限定76件の成功は親の観測値であり、担当4が再実行したとは扱わない。担当4自身の観測は上記専用13helper成功・AST/help・人工圧縮測定に限る。実機学習/本番圧縮容量/実速度は未確認のまま。
