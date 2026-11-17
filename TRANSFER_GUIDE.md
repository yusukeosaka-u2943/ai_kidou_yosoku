> 2026-11-15更新：本版の学習・モデル評価はMamba-2のみです。最新仕様はREADME_MAMBA_ONLY.md参照。

> 2026-11-14改訂：この文書は初期版の記録です。現行設定は h=3、δ=1 m です。設定変更・適用・再開手順は README_H3_UPDATE.md を参照してください。

# 後日Linuxへ転送する手順（今回は未実施）

2026-11-13更新：h=0.01、δ=1 mは指定済みです。適用後は
`bash scripts/run_position_fd_all.sh`で有効化・再ビルド・小規模・教師生成・診断・本番・再検算を一括実行できます。
詳細は`ALL_IN_ONE.md`。以下の個別手順は段階ごとに実行する場合の説明です。

## 転送物と前提

`transfer/`の内容はプロジェクトルートからの相対パスです。
同じ内容の`mamba2_1_position_update.zip`も用意します。仮想環境、キャッシュ、
過去の実行結果、学習済み重み、大容量の既存データは含めません。
コピーするファイルの全一覧は`PAYLOAD_FILES.md`と`POSITION_UPDATE_MANIFEST.json`。

前提は今回参照したLinux mamba2_1と、既存のPython/公式Mamba-2/CUDA環境、
GNU Fortran、CMake、NAIF Linuxソース、既存runtime_data一式です。
既知のNRL密度集計修正済みFortranソースを前提とします。
既存依存ソースのハッシュも検査します。実行時依存ライブラリの追加はありません。
Windows確認で使うpytestはテスト用です。

Linuxの旧実行・旧結果・旧ビルドは保持してください。**実行中のプロジェクトへ
コードを重ねないでください。**適用用スクリプトも対象内のorbit_policy実行を検出すると停止します。

## 1. 差分の確認と適用

既存の仮想環境を有効化した端末を使用します。以下の`python3`はその環境のPythonです。
ZIPは既存プロジェクトへ直接展開せず、別の一時転送フォルダーへ展開してください。
そこから確認します。以下の作業はユーザーが後日行うためのもので、今回は行っていません。

```bash
# 展開した転送用フォルダー内で実行
python3 scripts/apply_position_update.py \
  --target "$HOME/ai_kidou_yosoku/mamba2_1"
```

既存版が参照元と一致するか、追加ファイルが既存作業に衝突しないかを検査するだけです。
差分がある場合は停止します。内容確認後に適用します。

```bash
python3 scripts/apply_position_update.py \
  --target "$HOME/ai_kidou_yosoku/mamba2_1" --apply
cd "$HOME/ai_kidou_yosoku/mamba2_1"
python3 scripts/verify_position_update.py
```

変更前ファイルは`repairs/before_position_fd_19_<日時>_<識別子>/`へ保管します。
廃止する旧ファイルは次の2つだけです。適用スクリプトは保管後に削除します。

- `orbit_policy/configs/production_100.json`
- `orbit_policy/configs/smoke_real.json`

Qは独立ファイルではなく既存モデル・学習・パイプライン内にあったため、そのソースを
差し替えています。過去の`runs/*/models/*/q`やQ検証結果は削除しません。
旧ランチャー2本は新手順を表示して停止する形に変更します。
旧`verify_transfer.py`は旧配布物の検査なので、更新後は上記の専用検査を使ってください。

## 2. 新Fortran実行ファイルのビルド【必須】

変更箇所は`history_mlp/native/build_native.py`と、control/serverのFortranソースです。
元の力学ソースは変更せず、生成時にDTMの現在特徴を返す処理を追加します。
**ソースをコピーしただけでは実行ファイルは更新されません。必ず別ディレクトリへ
再ビルドしてください。旧実行ファイルは新しい特徴取得コマンドを処理できません。**

```bash
python3 -m history_mlp.native.build_linux \
  --repo source --spice-root external/naif/toolkit \
  --output build_position_fd_19_v3 --build-type Release --jobs 4
```

同名の新ビルド先に既存作業がある場合は上書きせず確認してください。
生成manifestの`feature_protocol`は`dtm-current-state-19-v3`である必要があります。
設定はこの新しい実行ファイルとbriefを指しています。
`verify_sampled`は旧BLOCK伝播用で、本版の1秒FEATURESプロトコル確認には使いません。

## 3. 小規模・特徴・有限差分を実Fortranで確認

```bash
bash scripts/run_position_fd_19.sh smoke
```

δ=1 m、h=0.01はユーザー指定値です。実Fortranでの安定性を確認済みという意味ではありません。小規模でも安定性検査に失敗した場合は結果を確認し、
無条件に許容差を緩めないでください。公式GPUの確認には小規模設定のコピーを新規作成し、
model.backend=official、device=cuda、新しいoutput_dirを明示して同じ工程を確認してください。
既存設定を直接編集すると転送ハッシュと一致しなくなるため、実験用コピーを使います。

## 4. 本番ケースのデータ生成とvalidation診断

```bash
bash scripts/run_position_fd_19.sh plan
bash scripts/run_position_fd_19.sh teachers
python3 -m orbit_policy.diagnose_position \
  --config configs/production_64.json --output checks/position_fd_diagnostics_01 \
  --cases 3 --points 8 --deltas 1 --widths 0.01
```

この教師生成も100ケース×6000秒の重い処理です。旧15特徴データを新形式として
再利用しません。δ=1 m、h=0.01の指定設定で生成します。
診断で中心S=1だけを使う場合は、それを学習済みAIの診断と解釈しないでください。

## 5. 指定済みの値で学習・追加収集・評価

初めて本版を適用する場合は、設定コピーやfreezeは不要です。
一括実行では診断成功後に`production configs/production_64.json`を自動実行します。
以下のfreezeは、以前の未確定設定で19特徴データの収集を始めていた場合の参考手順です。

```bash
cp configs/production_64.json configs/production_position_selected.json
```

コピーした設定で、validation診断から`position_loss.position_huber_delta_m`と
`finite_difference_h`を選び、`delta_provisional=false`、`h_provisional=false`にします。
出力先・宇宙天気定義・ケース・物理条件・モデル構造は変更しません。
定義を変える場合は別実験が必要です。

```bash
python3 scripts/freeze_position_training.py \
  --config configs/production_position_selected.json \
  --diagnostics checks/position_fd_diagnostics_01/diagnostics.json
bash scripts/run_position_fd_19.sh production configs/production_position_selected.json
```

freezeはモデル重みがまだない段階で、検証済みδ/hだけを確定します。
以前の収集設定を保存し、同一の収集軌道を保持します。物理・ケースなどの変更は拒否します。
学習後にδを比較する場合は別出力の実験にし、testで設定を選ばないでください。

## 保存される結果

- `models/000/`と`models/001/`：追加前後の各モデルのbest/last、損失履歴。
- `generations/000/`と`001/`：現在状態・19特徴列・参照・ケース・時刻対応の記録。
- 各モデルの`position_oracle/`：有限差分安定性、失敗情報、実測伝播回数と時間。
- `evaluation/000/`と`001/`：同条件のRMSE・最大・RTN・S・失敗率・時間。
- `saved_results_verification.json`：保存値からの再検算結果。

データ欠測、非有限値、片側伝播失敗、勾配不安定は明示的に停止します。
模擬試験の成功は実Fortran・CUDAの合格条件の代わりにはなりません。
