# 担当2: 探索なし収集・保存再開

変更対象は orbit_policy/collection.py、orbit_policy/io.py、tests/no_search/test_collection_io.py。
この説明書以外を参照元 mamba2_2 へ書き込まない。収集をimportだけで起動しない。

## 通常経路

- gen0: splitを問わず nrlmsis2.1 とDTM2020を同じUTC epoch・同じ初期6成分から開始する。
- 基準は1TCG秒ずつ、DTMも1TCG秒ずつ進める。DTMの実適用Sは全区間1。
- duration120は120区間・121状態。UTC終了時刻は既存のデータ有効範囲用包絡であり、sim.total_secondsが120より長くても120TCG秒だけを使う。
- gen>0: 初回catalogの基準状態を検証して再利用し、trainだけを固定best policyで自己走行する。
- history_windowは現行repeat_initial_v1を使用。各特徴はその時刻のDTM自身の状態へ問い合わせ、次区間へNRL状態を代入しない。
- 符号付き絶対Sをそのままpropagateへ渡す。旧探索範囲への制限やクリップなし。
- 候補探索、教師Sラベル、候補ログ読込、Q/MLPの呼出なし。S=1は実制御値としてのみ記録。

## 保存形式と再開

新schema orbit-policy-120s-no-search-v5 の features/states/reference/times/applied_S/decision_times を保存。
I/Oは旧schema、旧actions/teacher_S/behavior_actions/candidates等のラベル形式を拒否する。
各時系列の長さ、連続TCG時刻、初期6成分、features[t+1,13]とapplied_S[t]の一致を確認。
initial_S1の実Sはすべて1、model_identityはNoneでなければ拒否。

出力は run/collections/generation/split/case_id 以下。ensure_output_pathで修正先外への出力を拒否。
NRL reference_checkpoint.jsonとDTM checkpoint.jsonは原子的に保存し、各prefixのschema/時刻/checksum/ケース/コード/資源/モデルを照合する。
NRL checkpointはtimes+statesのchecksumと連続時刻を確認。失敗した区間の直前の有効prefixから再開。
失敗の記録はfailure_時刻.jsonとして保持し、正常完了へ復旧しても過去の失敗を削除しない。
完了catalogとnpz checksumが有効ならnativeセッションを開かずにskipする。
completedの別内容への差替えは拒否。ケース単位のexclusive lockで同時writerを防ぐ。
POSIX同一hostの終了済みPIDだけstale lockを回収し、他hostやWindowsでは自動回収しない。

collect_casesはstreaming generator。ThreadPoolExecutorのpendingを2*workers以下に保ち、22万futureを一括確保しない。
各ケースの状態はSQLite catalogへ、集約はgeneration別jsonへ記録する。

## 確認範囲

- 3担当ファイルのcompile/AST構文検査に成功。collectionに探索module import/teacher_step呼出がないことを静的確認。
- Windowsでnumpy 2.3.5、pytest 8.4.2のimportに成功。
- Windows torch importは既存OpenMP DLL重複Error #15で失敗したため、環境を変更せずWindowsのpytest実行は見送った。
- 親エージェントがLinuxで本ファイルの2区間fake単体10件と親のcatalog/CLI単体4件を個別選択して実行し、計14 passedと報告した。
- その後reference checkpointのtimes+states checksum/連続時刻検証、およびlock先mkdir前のpathガードを追加した。構文確認済み、統合時再検査を依頼。
- 単体ではFakeSessionを明示注入し、conftestは実native/process/pipeline/train入口へ到達すると即失敗させる。
- 実ケース抽選、実Fortran、GPU学習、自己走行ジョブ、閉ループ評価、E2Eは一切実行していない。
- 実機のFortranの応答、資源有効範囲、収集速度、GPU推論、精度は未確認。mock成功を実機成功と見なさない。
