> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

# 後日のLinux実行手順（今回未実行）

既存のcollectジョブは元のmamba2_DAgger_1で動作を続けています。以下は別schema/別runの新実装です。既存ジョブをこのスクリプトが停止・置換する処理はありません。新規実行のタイミングはユーザーが決めてください。

既存仮想環境を有効化してから:

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1/_revisions/brent_raid_mixed_v3"
bash scripts/run_brent_raid.sh check
```

checkはRAID/設定/容量の読み取りだけで、ケース抽選・ビルド・計算・学習を開始しません。退避先登録や質問はありません。指定rootは/mnt/raid5data/ai_kidou_yosoku。マウントやrootがなければ通常ディスクへfallbackせず停止します。sudo/マウント/権限変更はユーザー側の作業です。

必要なら明示的な小probeだけ再確認できます:

```bash
python -B scripts/check_raid_storage.py --probe
```

今回の親によるprobeは既に成功済みです。

ユーザーが後日本番を開始するときの一括コマンド:

```bash
bash scripts/run_brent_raid.sh all --execute
```

0 RAID/設定/容量→1新BLOCKビルド→2全ケースplan/外部データcoverage→3初回S1収集＋train教師→4初回mixed学習→5DAgger追加1回＋再学習→6世代0/1閉ループ評価→7保存検証です。実処理のため長時間/大容量となります。run namespaceとbuildはRAID側、ログも同namespace/logsへ一意保存。一括スクリプトは既存環境のPythonを使い、依存インストールや環境作り直しをしません。管理者権限不要。追加依存なし（既存NumPy/PyTorch/公式Mamba2/CUDA/Fortran/NAIFを前提、SciPyの追加は不要）。

段階別に行う場合:

```bash
export ORBIT_CONFIG="configs/production_50s.json"
python -B scripts/build_native_50s.py --check-toolkit
python -B scripts/build_native_50s.py --execute --jobs 4
python -B -m orbit_policy plan --config "$ORBIT_CONFIG" --execute
python -B -m orbit_policy collect --config "$ORBIT_CONFIG" --block train-00000 --execute
# 残りtrain-00001..00099、validation-00000、test-00000も保持して収集
# 全件を収集する場合は--blockを付けずcollectを実行
python -B -m orbit_policy collect --config "$ORBIT_CONFIG" --execute
python -B -m orbit_policy train --config "$ORBIT_CONFIG" --generation 0 --execute
python -B -m orbit_policy dagger --config "$ORBIT_CONFIG" --generation 1 --execute
python -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 0 --execute
python -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 1 --execute
python -B -m orbit_policy.verify_saved /mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/brent_raid_mixed_v3/runs/production_200000_100_100
```

新Fortranソースのため新ビルドが必要です。旧build_dagger50_v1を上書き/自動流用しません。Linux NAIF Toolkitは既存のSOURCE_PROJECT_ROOT/externalや兄弟mamba2_2等から読み取り参照します。不足時は--spice-rootまたはORBIT_SPICE_ROOTで既存Linux Toolkitを指定してください。Windows Toolkitではビルドできません。

旧ケース/データ/checkpointを新runへ移すコマンドは用意していません。異なる探索/伝播/損失/応答の旧成果物を混ぜると明示停止します。使用済みtrainをblockごとに捨てません。各epochは全初回/追加trainを巡回します。

混合位置項はPCHIP応答の近似で、観測S範囲外・失敗gapではSをclipせず停止します。停止した場合、理由を確認し、未確認の外挿や仮0埋めで通さないでください。実物理精度/速度は今回未確認です。
