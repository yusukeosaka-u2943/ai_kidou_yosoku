# v4 後日の実行手順

これは「現在の2,000ケースだけで初回学習→DAgger→同じケースの追加学習→次の2,000」の新実装です。過去blockの復習・最後の全件学習はありません。旧v3のallコマンドの順序は変えていないため、**必ず以下のv4フォルダーへ移動**してください。

既存の仮想環境を有効化した後:

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1/_revisions/blockwise_dagger_v4"
bash scripts/run_blockwise.sh check
```

checkはRAID/設定/容量の読み取りだけです。新データ/モデル/ビルドを生成しません。RAID root=/mnt/raid5data/ai_kidou_yosoku が既存・マウント済み・rwである必要があります。sudo/マウント/権限変更/root作成はしません。

本番をユーザーが後日開始する場合:

```bash
bash scripts/run_blockwise.sh all --execute
```

順序:

0 RAID/設定/容量確認。
1 v4 RAID namespace/build/native50に専用ビルド。
2 seed固定の全ケースメタ情報をplan、全区間データcoverage確認。
3 validation100を教師なしで収集。
4 train-00000の初回S1＋教師→初回学習→同block DAgger＋教師→同block追加学習。
5 前block post bestの重み・optimizerを引き継いでtrain-00001へ。train-00099まで100回。
6 test100を教師なしで収集。
7 最終block post bestを評価。既定ではtrain/validation/testを評価するが重み更新なし。
8 保存artifact/hash/件数/時刻/参照の検証。

全処理はRAID namespace=/mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/blockwise_dagger_v4。runはruns/production_200000_100_100_blockwise、ログはlogs/の一意ファイル、一時・kernel cacheはscratch/です。退避登録・対話質問・過去データ削除を要求しません。旧ジョブの停止機能もありません。

段階別に確認しながら進める場合（以下は全て実処理、今回は未実行）:

```bash
export ORBIT_CONFIG="configs/production_50s.json"
python -B scripts/build_native_50s.py --execute --jobs 4
python -B -m orbit_policy plan --config "$ORBIT_CONFIG" --execute
python -B -m orbit_policy collect --config "$ORBIT_CONFIG" --block validation-00000 --execute
python -B -m orbit_policy run-block --config "$ORBIT_CONFIG" --block train-00000 --execute
python -B -m orbit_policy run-block --config "$ORBIT_CONFIG" --block train-00001 --execute
# 残りのblockを自動継続する場合。完了phaseは検証して再利用し再学習しない。
python -B -m orbit_policy run-all --config "$ORBIT_CONFIG" --execute
```

run-blockの4段階をさらに分ける場合:

```bash
python -B -m orbit_policy collect --config "$ORBIT_CONFIG" --block train-00000 --execute
python -B -m orbit_policy train --config "$ORBIT_CONFIG" --block train-00000 --phase initial --execute
python -B -m orbit_policy dagger --config "$ORBIT_CONFIG" --block train-00000 --execute
python -B -m orbit_policy train --config "$ORBIT_CONFIG" --block train-00000 --phase post_dagger --execute
```

次blockの初回学習は前blockのpost完了を要求します。dagger単独コマンドは収集だけで、追加学習は自動開始しません。run-blockが4段階をまとめます。testは初回学習の前提ではありません。run-allが最後に用意します。

最終評価・保存検証だけを再開する場合:

```bash
python -B -m orbit_policy final-evaluate --config "$ORBIT_CONFIG" --execute
python -B -m orbit_policy.verify_saved /mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/blockwise_dagger_v4/runs/production_200000_100_100_blockwise
```

モデルはrun/models/blocks/train-00000/initial/mamba2/best.pt、同post_dagger/mamba2/best.pt等です。対応する各phase直下のscaler.jsonをセットで使います。last.ptは再開用。最終利用モデルはtrain-00099/post_daggerのbest。phase_summary.jsonにsource/前段/ファイルSHAが保存されます。

中断後は同じv4コード・設定で同じallを実行します。現在phaseのlastから完了epoch単位で再開し、完了phaseは再学習しません。残った所有lockやhash不一致は自動で消したり上書きせず停止します。使用済みデータも保存整合性検証に必要なので、無断で削除しないでください。

既存仮想環境にpython名がない場合、一括scriptはpython3も探索してsys.executableを使います。ORBIT_PYTHONで既存venv実行ファイルを指定することも可能です。依存追加や新venv作成は行いません。

Fortran/実GPU/実機再開/精度/速度の確認は今回未実施です。PCHIP位置応答の範囲外ではSをclipせず停止します。過去データを再学習しないため忘却の可能性はあります。検査範囲はV4_REPORT.mdを参照してください。
