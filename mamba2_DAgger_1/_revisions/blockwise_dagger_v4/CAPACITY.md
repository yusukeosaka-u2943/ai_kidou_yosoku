> この文書はコピー元の過去の仕様・検査記録です。現在のブロック専用v4はV4_REPORT.md、実行手順はV4_RUN_LATER.mdを参照してください。

> このファイルはコピー元の過去の仕様・検査記録です。隔離v3の現行仕様と結果はV3_REPORT.md、実行手順はV3_RUN_LATER.mdを参照してください。過去の成功件数を今回再実行した意味ではありません。

# 保存容量監査 v2

2026-12-07。対象に本番の生成済みデータはなく、実測保存量は0bytesです。以下は元のfloat64/int64配列と件数からの非圧縮設計値です。圧縮後の本番容量ではありません。

| 内訳 | 非圧縮設計値 |
|---|---:|
| 旧形式：初回＋DAgger1回＋完了checkpoint＋初回NRL | 約537.13GiB |
| v2：NRL共通保存 | 約53.70GiB |
| v2：初回episode | 約67.21GiB |
| v2：DAgger追加1回episode | 約67.14GiB |
| v2：生成journal整理後の主配列合計 | 約188.06GiB |
| v2：生成journalを保持した主配列合計 | 約376.12GiB |

教師status/探索監査、由来JSON、SQLite、pack framing/cursor/RNG、ファイルシステム割当、学習best/last、評価軌道、一時書込み・退避コピーは追加です。これらの本番サイズと本番圧縮率は未測定です。NRLの時刻列は明示的な可逆grid表現＋全int64復元値のhashなので、同じ時刻ndarrayを全caseへ追加しません。時間分解能や値の変更ではありません。

設計式では N=6000,K=120,全case=200200,train=200000,追加世代1。NRL状態/ケース=(N+1)*6*8bytes。従来episode数値=647320bytes、NRLを除いたepisode数値=359272bytes、train教師の数値/maskは1200bytes追加。詳しい計算はcapacity.estimateが出します。

人工ゼロ配列101×6float64の小fixtureは4848bytes→NPZ242bytesでした。この圧縮率4.99%は人工配列だけの観測で、実軌道・教師ログへ外挿しません。容量判定はこの比率を使いません。

空き80GiBに全件が収まるとの判定はしません。full収集は既知の非圧縮数値と保持journal・書込み一時領域・reserveだけでも不足と判定します。2,000ケースの許可は、その波の既知数値領域だけの確認です。全trainの保管先や未測定付帯領域の保証とは別です。

退避先は明示rootだけで、自動合算・自動配分しません。primaryを持つ退避先が失われた場合も、空きのある親ディレクトリを代用して成功扱いしません。コピー時には実artifactサイズ・一時複製・reserveを確認し、原本は保持します。他プロジェクトのデータ削除、精度低下、履歴/時刻の間引きへのfallbackはありません。

読み取り専用コマンド：

```bash
python -B scripts/estimate_capacity.py --config configs/production_50s.json
python -B scripts/estimate_capacity.py --config configs/production_50s.json --audit
python -B scripts/estimate_capacity.py --config configs/production_50s.json --check-space
python -B scripts/estimate_capacity.py --config configs/production_50s.json --check-space --block train-00000
```

不足時はexit2。保存先別・種類別・世代別の実測と、未測定部分が別欄です。後日の生成/退避手順はSTORAGE_V2_GUIDE.md、今回の検査範囲はSTORAGE_V2_REPORT.mdに記載しています。
