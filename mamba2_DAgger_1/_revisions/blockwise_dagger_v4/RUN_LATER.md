> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

> 保存v2のブロック・容量確認・退避を含む現行手順はSTORAGE_V2_GUIDE.mdです。以下は従来段階コマンドの参考です。

# 後日ユーザーが実行する手順

以下は今回実行していません。各実処理に --execute が必要です。全工程を隠れて起動するrun-allは設けていません。管理者権限・sudo・新しい仮想環境の作成は前提にしません。既存のCUDA版PyTorch、公式Mamba-2、Linux Fortran/NAIF環境を利用します。依存は orbit_policy/requirements*.txt に一覧があります。今回追加インストールはしていません。

既存の仮想環境を先に有効化し、そのPythonを取得します。固定されたvenvパスは要求しません。

```bash
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1"
ORBIT_ACTIVE_PYTHON="$(type -P python || type -P python3)"
export ORBIT_PYTHON="$("$ORBIT_ACTIVE_PYTHON" -c 'import sys; sys.prefix != sys.base_prefix or sys.exit("既存の仮想環境を有効化してください"); print(sys.executable)')"
ORBIT_CONFIG="configs/production_50s.json"
"$ORBIT_PYTHON" -B -m orbit_policy inspect --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B scripts/estimate_capacity.py --config "$ORBIT_CONFIG"
```

ビルド前にLinux版NAIF Toolkitを読み取り検査できます。自動候補は新実装/external、../mamba2_2/external、../mamba2_1/externalの順です。Windows版は拒否します。必要なら --spice-root "/既存のLinux/toolkit" を指定してください。

```bash
"$ORBIT_PYTHON" -B scripts/build_native_50s.py --check-toolkit
"$ORBIT_PYTHON" -B scripts/build_native_50s.py --execute --jobs 4
```

新実装専用の build_dagger50_v1 へビルドします。ソースをコピーしただけでは実行ファイルは更新されません。不完全な既存ビルドや異なるハッシュを無断で上書きしません。エラー時はその内容を調べてください。

次は実際に200,200ケースを抽選・保存し、全区間のデータ範囲を検査します。データ不足で停止した場合、日時変更・再抽選・外力OFFで通過させません。

```bash
"$ORBIT_PYTHON" -B -m orbit_policy plan --config "$ORBIT_CONFIG" --execute
```

次の収集は非常に大規模です。CAPACITY.mdで計算量・保存量を確認してから、必要な段階だけを実行してください。S探索はtrainだけです。

```bash
# 初回S=1収集とtrain教師付け
"$ORBIT_PYTHON" -B -m orbit_policy collect --config "$ORBIT_CONFIG" --execute
# 初回学習：epoch末のvalidationはFortran閉ループ位置評価
"$ORBIT_PYTHON" -B -m orbit_policy train --config "$ORBIT_CONFIG" --generation 0 --execute
# 前世代bestでtrain自己走行＋別分岐教師付け＋追加学習
"$ORBIT_PYTHON" -B -m orbit_policy dagger --config "$ORBIT_CONFIG" --generation 1 --execute
# 世代0/1を同じケース・同じ条件で比較。標準ではtrainを含む全split
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 0 --execute
"$ORBIT_PYTHON" -B -m orbit_policy evaluate --config "$ORBIT_CONFIG" --generation 1 --execute
# 保存済みファイルだけを検査（実計算なし）
"$ORBIT_PYTHON" -B -m orbit_policy.verify_saved runs/dagger50_200000_100_100_storage_v2
```

同じ段階を再実行すると同じ由来の完了ファイルを照合し、未完了は50秒のcommit境界から再開します。別条件のファイルへ無断で上書きしません。同一ケースの.collection.lockがあれば停止し、自動解除しません。強制終了後に残った場合も、所有者と実行状態を確認してから手動対応してください。checkpoint/receiptの更新途中に停止して両者が不一致になった場合は、安全のため保存を保持して停止します。自動再生成・再抽選は行いません。

best.ptはモデル選択結果、last.ptはoptimizer/RNG/early stoppingを含む再開点です。再開にbestを代用しません。世代ごとにモデル・データ・評価を保存します。標準化は初回trainで固定です。

確認済みA仮値はDESIGN_LOSS_A.mdにあります。設定調整にはvalidationを使い、testで調整しないでください。旧checkpointや毎秒履歴のデータを今回のschemaとして読み込むことはできません。
