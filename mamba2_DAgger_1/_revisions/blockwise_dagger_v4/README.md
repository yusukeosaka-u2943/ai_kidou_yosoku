# mamba2_DAgger_1 — blockwise DAgger v4

2026-12-09。各train2,000ケースを「初回学習→同じケースでDAgger→同じケースだけで追加学習」と処理し、前post bestの重み・optimizerを次blockへ渡します。過去blockの再学習・復習・最後の全件仕上げはありません。ファイルはRAIDへ保存して保持します。

- 変更・限定検査・制限: [V4_REPORT.md](V4_REPORT.md)
- 後日のコマンド: [V4_RUN_LATER.md](V4_RUN_LATER.md)
- 共通API・担当: [V4_CONTRACT.md](V4_CONTRACT.md)

新コードは_revisions/blockwise_dagger_v4に隔離。元v3と既存成果物は変更していません。保存namespaceは/mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/blockwise_dagger_v4。

既存仮想環境で `bash scripts/run_blockwise.sh check` は読み取りのみ。`all --execute` はユーザーが後日実行する実処理で、今回は実行していません。人工単体87件成功、実Fortran/GPU/性能は未確認。

コピーされたV3/STORAGE_V2/旧LOSS_A文書は歴史的参考です。現行のscope・再開・標準化・出力先は上記V4文書を参照してください。
