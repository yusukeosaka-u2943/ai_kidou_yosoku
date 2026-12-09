> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

# 損失設計：承認済みA方式

2026-12-02にAを採用し、次の仮値もユーザー確認済みです。本番での最適値や精度は未確認です。

現在の保存DTM状態と同時刻のNRL状態の3次元位置差を e[m]、教師を S*、線形出力を S_theta とします。

    w(e) = min(100, 1 + (e / 1m)^1)
    L = mean( stop_gradient(w(e)) * ((S_theta - S*) / 1)^2 )

設定は loss.mode=teacher_regression_weighted、s_loss=mse、s_scale=1、position_scale_m=1、position_weight_power=1、position_weight_max=100。parameter_status=provisional_user_confirmed_2026_12_02 です。重み上限100はサンプル重みだけを制限します。教師S・AIのS・実適用Sには適用しません。

eはAI出力前の現在状態から決まり、重みをdetachします。勾配は教師Sとの差からだけ流れます。位置誤差の大きい行ほど教師追従の寄与が大きくなるA方式です。Fortranが返す位置誤差を単にTensorへ加える方式や、位置項そのものから重みを更新するB方式とは異なります。B用の新モデル・微分可能伝播器は追加していません。

学習バッチ内にはFortran伝播、S±h、有限差分oracleがありません。教師生成時の有限候補試行は残りますが、これはepoch内の勾配推定とは別です。旧h=3や位置Huber delta=1mは今回の学習損失へ流用しません。将来SのHuberへ変える場合は、無次元化したS残差用のs_huber_deltaを別に明示します。

教師探索は全50個の1秒終点における位置距離の二乗平均[m^2]を目的にします。初期step=1、両符号へfactor=2で拡大、max_expansions=8、candidate_budget=41、scale_tol=0.001です。これは計算予算であり、Sの許容区間ではありません。現在S、0、1、両符号の候補と局所精密化を使用し、実際の試行範囲・停止理由・端選択・失敗を保存します。全実数上の大域最適とは断定しません。cost_rtol/cost_atolは目的変化の診断で、S幅収束と同一視しません。

数値的に平坦で教師Sを識別できない行はNaN＋明示mask/statusで保存し、回帰から除外・集計します。全候補失敗はfailedとして記録し、既定では学習開始を拒否します。試行予算で止まっても有限で識別可能な数値最良候補は、allow_budget_limited_teacher=trueの明示設定により使用し、件数を残します。0や1の仮ラベルで埋めません。

train損失とvalidation位置RMSE[m]は異なる尺度です。bestはvalidation位置RMSEだけで選び、改善しないepochもlastの現在重みで継続します。patience=10、epochs=100の設定を明記しています。testを標準化・調整・early stoppingに使いません。仮値の調整は今後validationで行い、testは最終確認に使用してください。
