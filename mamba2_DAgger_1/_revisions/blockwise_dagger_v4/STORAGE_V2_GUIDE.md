> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

# 保存容量対策 v2：保存・再開・退避の手順

2026-12-07。今回行ったのはコード改修と限定人工単体です。以下の実処理コマンドは後日用で、今回は実行していません。実データ生成、教師探索、学習、DAgger、実軌道評価、実データ転送・削除はゼロです。

## 維持する条件と新形式

train200000/validation100/test100、6000 TCG秒、S50秒更新、50秒間隔60×19履歴、毎秒状態、float64/SI/元の外力・積分精度・日時/軌道分布/seed規約を維持。教師はtrainのみ。Sの符号・上下限は制限しません。損失は既存のA（現在位置誤差による重み付き教師S回帰）のままです。混合位置/S損失とalpha式は検討案であり、この容量対策では実装しません。学習FD3伝播は追加しません。

新SCHEMAは orbit-policy-dagger-6000s-step50-history60x19-storage-v2、保存形式は orbit-artifacts-shared-nrl-v2、出力は runs/dagger50_200000_100_100_storage_v2 です。旧形式・旧checkpointは通常読込で拒否します。旧データの自動移行はありません。io.load_legacy_episodeは明示的な読み取り専用検査だけです。

## 配置と参照関係

```text
runs/dagger50_200000_100_100_storage_v2/
  cases.sqlite3                  固定ケース・seed・split内順序
  artifacts.sqlite3              artifact ID→名前付き保存先＋相対位置
  episode_catalog.sqlite3        ケース・世代・完了・参照ID
  blocks/
    train-00000/                 train内順序0..1999
      references/nrl-<hash>.npz  このケースのNRLは1回だけ
      generations/000/<case>/
        episode.npz              DTM状態・特徴・実S・教師S等。NRL配列なし
        candidates.jsonl.gz      trainだけの教師監査
        _resume/reference/       初回NRLの途中保存
        _resume/episode/         DTM生成の途中保存
      generations/001/<case>/    同じNRL IDでDAggerを保存
      evaluation/000/<case>/    評価用の保存物は別role
    train-00001/ ... train-00099/
    validation-00000/            教師なし
    test-00000/                  教師なし
  models/000/,001/               学習用best/lastと固定scaler
  evaluation/000/,001/           位置指標の集計
```

各NRLの同一性には、ケース全体、UTC、初期状態、TCG/GCRF/SI、NRLMSIS2.1、物理・外部データの内容由来、時刻列、状態dtype、schemaと内容SHAを含めます。各episodeはNRLのartifact ID/内容SHAで参照します。日時・ケース・物理・内容が違えば共通化しません。

NRLの固定TCG整数時刻列は start=0/step=1/count/dtype=int64 の明示的な可逆grid表現で保存し、復元した全時刻列のハッシュを検証します。毎秒の点や整数精度を減らす処理ではありません。状態は元のfloat64配列のままです。

共通読込層がartifact IDからprimary保存先を解決します。NRLやepisodeの欠損・破損は停止し、0埋め・他ケース・旧コピーへの暗黙fallback・再計算で通しません。Dataset cache内でもepisode/NRLの存在を確認し、場所・statが変われば再SHA照合します。検証cacheも256件、配列cacheは既定2ケース、先読みは現在0です。

## 軽量checkpointと完了後整理

生成用journalは header.json、frames.dat、checkpoint.json の3ファイルです。frames.datへ初期行と50秒ごとの追加分だけを可逆圧縮して追記します。cursorにはbyte offset/length/SHA、確定長、現在状態、前回S、RNG、設定/モデル/外部データIDを保持。NRLはdescriptorのみで、各commitに全軌道を再複製しません。

再開は確定済みframeの時刻・内容・hashを検証し、そのprefixから状態・履歴を復元します。未commitの末尾は完成データとして採用せず、同じ所有journalの検証済みprefix以降だけをrollbackし、回復記録を残します。最初のcursor確定前の不完全初期化や既存所有lockは自動解除せず明示停止します。

整理対象は「完成episodeが読める、必要な教師監査が一致、NRL IDが解決、時刻/行数/内容が一致、catalog完了、journalなしで読込可能」を満たす生成用journalだけです。dry-runでファイルと根拠とbyte数を表示し、execute時にケース所有lock下で再検証します。完成episode・NRL・教師監査・学習best/last・他プロジェクトは削除対象にしません。評価再開journalもこの生成用整理とは別です。

## 2,000ケースと学習の関係

split内の抽選順序からblockを決め、trainは100ブロックです。この配置追加はケースの乱数列・分布を変えません。全初回trainと全追加trainを遅延参照し、全ブロックを巡回して1epochとします。ブロック切替でモデル/optimizer/scalerをリセットしません。validation/testは別管理です。

shuffle順とsampler cursor/RNGはモデル・optimizerのlastと同じepoch commitへ保存します。epoch途中の中断は未commit epoch全体をlastへ戻し、同じ順で再実行します。cursorだけ先へ進めて欠落・二重更新する方式ではありません。バッチごとの巨大なlast複製は追加しません。

## 後日のコマンド

既存の仮想環境を有効化してから：

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1"
ORBIT_ACTIVE_PYTHON="$(type -P python || type -P python3)"
export ORBIT_PYTHON="$("$ORBIT_ACTIVE_PYTHON" -c 'import sys; sys.prefix != sys.base_prefix or sys.exit("既存の仮想環境を有効化してください"); print(sys.executable)')"
ORBIT_CONFIG="configs/production_50s.json"
```

読み取りだけの確認：

```bash
"$ORBIT_PYTHON" -B -m orbit_policy inspect --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli audit --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli list-blocks --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli space-check --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli space-check --config "$ORBIT_CONFIG" --block train-00000
```

不足時はexit2で停止します。2,000ケースの既知数値領域が許可されても全実験の容量保証ではありません。圧縮率を未測定のまま容量確保に加算しません。

保存形式だけの変更なので、それを理由とするFortran再ビルドは不要です。まだ実行ファイルがなければ、従来のLinux NAIF確認と scripts/build_native_50s.py --execute --jobs 4 が別途必要です。今回ビルドはしていません。

全固定ケースのメタ情報・データ範囲を用意する段階（後日実行、20万件を実抽選する）：

```bash
"$ORBIT_PYTHON" -B -m orbit_policy plan --config "$ORBIT_CONFIG" --execute
```

退避先はユーザーが実在する場所を指定します。下記のARCHIVE_DIRは自分で決めた値へ置き換えてください。未指定のまま実行しません。登録は保存先選択であり、データコピーはしません。

```bash
ARCHIVE_DIR="/ユーザーが指定した退避先"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli register-root --config "$ORBIT_CONFIG" --name cold --destination "$ARCHIVE_DIR"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli register-root --config "$ORBIT_CONFIG" --name cold --destination "$ARCHIVE_DIR" --execute
```

例として最初のtrainブロックを生成し、生成checkpointの整理候補を確認します。

```bash
"$ORBIT_PYTHON" -B -m orbit_policy collect --config "$ORBIT_CONFIG" --block train-00000 --execute
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli cleanup --config "$ORBIT_CONFIG" --block train-00000
# 表示対象・理由を確認してから生成journalだけを整理
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli cleanup --config "$ORBIT_CONFIG" --block train-00000 --execute
```

完了ブロックの封印・退避。sealもcopyも最初はdry-runです。

```bash
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli seal-block --config "$ORBIT_CONFIG" --block train-00000
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli seal-block --config "$ORBIT_CONFIG" --block train-00000 --execute
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli copy-block --config "$ORBIT_CONFIG" --block train-00000 --name cold
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli copy-block --config "$ORBIT_CONFIG" --block train-00000 --name cold --execute
```

copy-blockはコピー→サイズ/SHA検証→registryのprimary切替→新参照読込の順です。失敗で原本を失いません。既存の同一ファイルは再利用します。元の作業コピーは自動削除せず、整理可能な候補として表示します。この元コピーの整理と、上記生成checkpointのcleanupは別です。元コピーが残っている間はその容量も使用中です。80GiBだけで全ブロックを保持できると扱いません。全データの長期保存先と作業コピーの整理計画が必要です。

train-00000～train-00099、validation-00000、test-00000の全データを保持してください。全ブロックが揃う前に、その2,000ケースだけで学習を完了するコマンドはありません。

```bash
# 全初回データが利用可能になってから
"$ORBIT_PYTHON" -B -m orbit_policy train --config "$ORBIT_CONFIG" --generation 0 --execute
# DAggerもブロック単位の追加収集。--block時は学習を開始しない
"$ORBIT_PYTHON" -B -m orbit_policy dagger --config "$ORBIT_CONFIG" --generation 1 --block train-00000 --execute
# 追加train100ブロックが全て揃ってから、初回＋全追加trainで再学習
"$ORBIT_PYTHON" -B -m orbit_policy train --config "$ORBIT_CONFIG" --generation 1 --execute
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 0 --execute
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 1 --execute
"$ORBIT_PYTHON" -B -m orbit_policy.verify_saved runs/dagger50_200000_100_100_storage_v2
```

学習前後の容量検査や全archiveの可用性検査で停止した場合、他データ削除や一部trainだけへの切替はしません。モデルのbest/lastを生成journalの代わりに使いません。

保存先のmount場所が変わった場合、同じデータを新しい場所に用意したうえで、明示的にrootを再結合します。全primaryファイルのサイズ/SHAが一致しなければ変更しません。

```bash
NEW_ARCHIVE_DIR="/ユーザーが指定した新しい退避先"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli rebind-root --config "$ORBIT_CONFIG" --name cold --destination "$NEW_ARCHIVE_DIR"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli rebind-root --config "$ORBIT_CONFIG" --name cold --destination "$NEW_ARCHIVE_DIR" --execute
```

設定にも同じarchive_roots名を記載した場合は、その場所とregistryを一致させてください。既定の空mapping＋CLI明示登録なら、選択済みの保存先はregistryから読みます。

## 教師記録と検証の限界

fullが既定です。auditへ明示変更すると候補ごとの詳細な目的値/終点/auditを省きますが、ケース/世代/判断時刻、開始状態・履歴指紋、設定/決定性/コードSHA、試行予算・停止/収束、採用S/評価値、試行S・失敗要約、NRL/物理由来を残します。何を省略したかと元詳細のhashを明記します。

候補軌道全体は元から保存していません。存在しない重複を削減したとは扱いません。保存verifyはfullなら記録上の候補最小値を検査、auditなら省略により検査できない範囲を表示します。どちらも実Fortranを再実行した証拠ではありません。
