> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

# Brent・RAID・混合損失 v3 統合報告

2026-12-08。対象はmamba2_DAgger_1。既存collectプロセスが稼働中のため、実装はその下の **_revisions/brent_raid_mixed_v3** に隔離しました。元のソース/設定/成果物とmamba2_2は変更せず、ジョブ停止・再起動もしていません。コピーしたのは373件・4,167,561bytesの小容量コード/設定/テスト/物理ソース/説明書だけで、runs・checkpoint・仮想環境・キャッシュ・旧ビルド・大容量外部データはコピーしていません。

適用AGENTS.mdは対象/参照元の親階層と作業コード配下の確認範囲で見つかりませんでした。最初にV3_CONTRACT.mdでschema、API、単位、時刻、保存形式、担当範囲、実行禁止を固定し、親が統合と再検査を担当しました。

## 担当と変更

| 担当 | 主な変更ファイル | 内容 |
|---|---|---|
| 1 Fortran・教師探索 | orbit_policy/search.py,native.py; history_mlp/native/history_mlp_server.f90,build_native.py,build_linux.py; scripts/build_native_50s.py; test_native_brent_v3.py | signed adaptive bracket＋Brent、50秒BLOCK、実プロトコル確認、毎秒fresh solver、RAID別ビルド |
| 2 RAID・収集 | raid_storage.py,collection.py,resources.py,storage_audit.py; scripts/check_raid_storage.py; test_raid_v3.py | マウント/rw/device/権限/空き検査、直接保存、train応答配列/指紋、厳密な再開、専用小probe |
| 3 AI | position_response.py,losses.py,datasets.py,ml.py; test_mixed_v3.py | 微分可能PCHIP、混合損失、train-only target、batch接続、新checkpoint契約 |
| 4 独立検証 | test_independent_v3.py; implementation_notes/v3_04_independent.md | 解析的勾配、探索/同状態/50点、split、RAID、旧checkpoint、物理・特徴SHAの独立読取と人工helper |
| 親 | __init__.py,config.py,contracts.py,pipeline.py,io.py,checkpoints.py,capacity.py,__main__.py,verify_saved.py,runtime_paths.py; configs; test_parent_v3.py; run_brent_raid.sh; 本説明書 | 新schema/設定/書込境界、応答保存・journal・監査整合、容量、一時/cache/log、検査と手順の最終統合 |

担当1/3は最終メモ前に利用上限で中断したため、親が配置済みコードを引き継ぎました。親レビューでcheckpoint保存側に不足していた4契約を指摘し、修正後に保存→読込の人工単体も通しました。専門担当の自己申告だけで完成と判断していません。全差分とSHAは_checks/brent_raid_v3/change_manifest.jsonです。

## 維持条件と新しい由来

train200000/validation100/test100、6000TCG秒、0..5950の120判断、S50秒保持、50秒間隔60×19履歴/最古2950秒前、初期行補完とvalid/padded数を維持。物理ソース、外力、GCRF/SI/TCG、元のDOP853誤差許容1e-10、毎秒出力、保存float64/int64、宇宙天気、ケース分布/日時/seed/split、Mamba構造・線形絶対S出力を維持しました。Sは負/0/正を許し、固定上下限・正値化・倍率更新・clipを加えません。

SCHEMAはorbit-policy-dagger-6000s-step50-brent-raid-mixed-v3。共有artifact形式はorbit-artifacts-shared-nrl-v2を継続しますが、科学的schema/探索/伝播/損失/応答契約が違う旧data/checkpointは新形式として受け付けません。旧成果物を自動移行・再解釈・削除していません。

## Brentと50秒一括伝播

J(S)=1/50 Σ(j=1..50)||r_DTM(t+j;S)−r_NRL(t+j)||²[m²]を維持。端点だけには変更しません。

探索は0/1/前回S/両符号の有限probeから符号付き幾何拡張で局所bracketを求め、保護付き放物線補間＋黄金分割のBrentを適用します。予算41、拡張上限8、既存tol等は維持。これは有限計算予算でありSの許容範囲ではありません。候補失敗も予算へ数え、失敗/未識別/未収束/停止理由/範囲/最良候補/全候補/Brent手順を記録し、大域最適と断言しません。[Brent法の参考](https://docs.scipy.org/doc/scipy/reference/optimize.minimize_scalar-brent.html)。SciPyの追加依存はありません。

新Fortran driverはBLOCKで50秒分を一括受信し、毎秒の6成分50点と終端auditを返します。各1秒で局所DOP853をinitialize/integrate/endpointRHS/destroyし、候補ごとの入力state/time/Sを復元します。物理式や積分刻み/精度を通信削減のために変える処理ではありません。

manifest dense_protocol=constant-S-sampled-reset-v2、branch_reset=fresh-dop853-per-second-v1、sample/control=1/50を検査し、実起動時にもHISTORY_MLP_BLOCK_READY 2 1 50を照合します。旧ビルドや毎秒IPCへのsilent fallbackは拒否します。

初回DTM走行はS=1、DAgger走行は固定policyのSを使い、教師候補の終端で走行状態を上書きしません。教師探索と応答はtrainだけ。validation/testでは教師も仮ラベルも要求しません。

参照元mamba2_2/orbit_policy/benchmark_teacher.pyを読み取りました。30秒既定・旧grid探索/cases.json・sampled-v1・候補軌道を比較する旧APIのため、そのまま新通常経路へは組み込んでいません。同開始状態/毎秒軌道/目的値/要求回数/ソース保護という確認観点を再利用しました。既存の約18倍という結果を今回再測定したとは報告しません。

## RAID直接保存

専用root=/mnt/raid5data/ai_kidou_yosoku。
新namespace=/mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/brent_raid_mixed_v3。

- runs/production_200000_100_100: cases/catalog/NRL/episode/教師監査/DAgger/生成journal/学習best-last/scaler/評価。
- build/native50: 新プロトコル専用ビルド。実行ファイルはまだ作っていません。
- scratch/<run_id>: 大きな一時ファイルとTorchInductor/Triton/CUDA cache。明示実行時だけ作成。
- logs/: 後日allスクリプトのログ。mktempで一意な新規ファイル。

通常経路で退避先を質問・作成・選択する工程はありません。2,000-case配置、NRL共通参照、遅延Dataset/少数case cache、逐次初回train標準化、全過去train保持は維持します。各blockで重み/optimizer/scalerを初期化したりデータを捨てたりしません。

RAID root既存、/mnt/raid5dataの実mountinfo、実効mount・device一致、rw、RXW、容量、symlink/入れ子mount逃避を検査します。不在/未マウント/読み取り専用ならmkdirや通常ディスクfallback前に停止します。sudo/マウント/権限設定/root作成はしません。通常read-only checkと実probeは分離しています。

小書込み試験は親が1回実施。RAIDはext4 /dev/mapper/DATA-Raid5DATA、free=7,478,100,094,976bytes。専用root下へ一意な4,122bytesをO_EXCLで作り、flush/fsync、読戻しSHA照合、同じ自分のinodeだけunlinkしてdirectory fsyncまで成功しました。既存ファイルは上書き/削除していません。証拠はraid_probe.jsonです。

collect_and_archiveの定義は、対象root/scripts/docs、home直下shell等の確認範囲では見つかりませんでした。実行中シェルの関数定義は未取得・未変更であり、削除済みとは扱いません。新しいrun_brent_raid.shは別名の明示的な実行入口で、未確認の関数を推測で作り直したものではありません。手動archive参照解決機能は既存データのため残しています。

## 新しい混合損失と勾配

L=mean[alpha*Jhat(S_theta)/(position_scale_m²)+(1−alpha)*((S_theta−S_star)/s_scale)²]。
alpha=detach(e)²/(detach(e)²+alpha_e0_m²)、eはS出力前の現在DTM−NRLの3D位置距離[m]。alpha_e0_m=1000、s_scale=1、position_scale_m=1000（後2つはユーザー確認済み仮値）。alpha(0)=0、alpha(1000)=0.5、下駄0.1/倍率0.8なし。尺度はalphaとは独立設定で、alpha0.5が損失/勾配の等寄与を保証するとは扱いません。

教師探索から同じ現在状態に対する成功候補(S,J(S))を取得し、形状を保つ区分3次Hermite補間PCHIPでJhatを作ります。[補間の参考](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)。Torchで補間式を評価するため、dJhat/dS→dS/dthetaの勾配が流れます。追加NN、学習中Fortran呼出し、S±h有限差分はありません。

これは **実Fortranの位置損失そのものの厳密な微分ではなく、保存した局所応答の近似勾配** です。現在位置の保存誤差やS=1の保存済み誤差を位置項へ足す方式でも、旧A重み付き回帰の置換でもありません。

補間は成功候補で観測した有限区間だけ有効です。失敗候補をまたぐ区間、孤立点、足りない応答、範囲外のpolicy Sは明示停止し、Sをclip/正値化/外挿/0補完しません。alpha=0の行では位置項は厳密にinactiveなので補間を呼びません。範囲外頻度や実データ近似誤差は未確認です。停止後に新しい候補を実計算で自動追加する機能はありません。

応答はtrainだけ4配列で保存: float64 S/J[120,41]、int64 count[120]、bool interval_valid[120,40]。未使用slotは明示NaN/Falseで正解を偽造しません。監査の指紋とepisode配列、full記録の候補内容を照合します。これらは教師targetでpolicyの60×19入力へ入れません。validation/testの未来軌道で近似器やscalerを学習しません。

追加の物理計算は0。補間・微分の演算がbatchごとに増えます。追加保存量は1train episode当たり84,480bytes（予算41/120判断）、初回＋追加1回の主配列で約31.47GiB増加。journal保持中は応答分も重複します。新形式の主配列は整理後約219.53GiB、journal保持中約439.06GiBの非圧縮見積もりです。教師JSON/status/由来/モデル/cache/評価/一時領域は別途。本番圧縮実容量は未測定。新v3 outputの生成済みデータ実測は0bytesで、旧runの生成済みデータは保持しています。

## checkpoint・互換性

checkpoint version3にloss/search/response/protocol契約、alpha式/e0/正規化、特徴/source SHA、データ由来、sampler/RNG/model/optimizerを保存。旧version、異なる探索/伝播/損失/応答/scaler/sourceは再開を拒否します。bestは実Fortranのvalidation閉ループ位置RMSE[m]で選択し、lastは別保存。新mixed学習lossと位置RMSEを同単位として比べません。初回train標準化を固定し、初回＋全追加trainで再学習します。

旧runを新runへ自動継続しません。既存データの転送・変換・削除は行っていません。新driverはFortranソースコピーだけでは使えず、ユーザーが後日新しいRAIDビルドを作る必要があります。旧実行ファイルを上書きしません。

## 実施した検査と未確認

- 新しい5単体ファイルを選択して **86 passed in1.23s**。実process/native/stage/training/E2E禁止guard。人工配列/解析式/一時保存/mockのみ。全旧test一式は走らせていません。
- Python68ファイルAST、37module import、設定、inspect、CLI/helper4種help、bash -n。import/config中にRNG・実工程・転送/整理・runtime mkdir入口をtrapし、新run/buildは未作成。
- コピー元の稼働コード等373件SHA不変、mamba2_2保護対象63件SHA不変、隔離側の物理/入力定義等300件SHA不変。
- 人工確認: Brent正負/固定範囲外/予算/失敗、50点MSE/同状態/単一BLOCK/handshake、alpha/両項個別勾配/範囲外、train-only/未来入力分離、応答保存とjournal再開、旧checkpoint拒否、RAID欠損/ro/device/権限/collision/破損、scratch配置/未mount時mkdir無し、監査指紋。
- 実RAID試験は上記の自分の小ファイル1個だけ。実データ生成/教師探索/学習/DAgger/eval/E2E/転送/削除/旧ジョブ操作はなし。

**未確認:** Fortranコンパイル、新旧実Fortranの数値一致、GPU学習、閉ループ精度、PCHIP実データ近似誤差/範囲外頻度、本番圧縮容量/全体I/O性能/速度向上。既存約18倍の速度結果は今回再測定していません。限定確認でエラーなしと、本番動作確認済みを区別します。

検査記録は_checks/brent_raid_v3/{static_final.json,capacity_final.json,raid_probe.json,unit_results.xml,unit_results.json,change_manifest.json}。後日の段階/一括コマンドはV3_RUN_LATER.md。今回それらは実行していません。
