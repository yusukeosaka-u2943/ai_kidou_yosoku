# Mamba-only改修の確認結果

Windows模擬テスト：30件成功（checks/windows_tests_mamba_only.xml）。
本番・小規模・模擬のmodel.kindsはmamba2だけ。MLP指定は拒否する。
MLPの生成時に失敗するようテストを設定し、その状態で初回学習・追加収集・再学習・
世代別評価・保存再検算・再開を完走。MLP重みフォルダー・評価CSVが新規作成されないことも確認。
入力19特徴、Mamba-2内部構造、位置損失、h=3.0、δ=1 m、ケース条件は入力ZIPから保持。
両ランチャーはWindows Git Bashで文法を確認。学習時間見積もりのモデル数も1へ修正。

実Fortran/CUDAでのMamba-only学習と本番は未実行。入力ZIPのevidenceは旧版の履歴。
元ZIPと既存結果を変更していない。Linuxへの転送・インストール・ビルド・プロセス操作は行っていない。
