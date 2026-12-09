# 担当1：current-blockデータ境界

所有ファイルはorbit_policy/block_data.py、tests/units/test_block_data_v4.py、本メモだけ。v3/元root/参照元/既存成果物/ジョブを変更していない。実データコピー・移動・削除、実Fortran/ビルド/学習/DAgger/eval/E2EやRAID probeは行っていない。

## 実装

BlockCatalogViewはtrainをSQL block_idで限定し、初回phaseはgen0、postはgen0+1だけを返す。generation上限や別blockへの拡張は拒否する。trainケース索引は最大2,000件（2世代最大4,000refs）、validation/testはそれぞれ最大100件。配列/履歴のキャッシュや複製はこの層にはない。

loadはcallerのblock_idだけを信用せず、現在blockから得たcanonical immutable metadataのcase/split/generation/artifact/contentSHA/provenanceと照合してから基底loadへ渡す。旧caseのblockフィールドだけを変更した場合や、現caseに旧artifactを混ぜた場合も配列IO前に拒否。ロード後もcase/split/generation/block/collection roleを検査する。

validation._baseline用lookupもある。unscoped基底lookupは呼ばず、現在train・validation・testの限定metadataだけから解決する。訓練Datasetを索引した後のvalidation参照でtrain2,000件を繰り返し再走査しないよう、完了した限定metadata queryを記録する。validationは一度100件を索引すると以後cache参照。いずれも試験用の仮ラベルではなく実catalog metadataを参照する。

data_identityはblock/利用世代/splits/内容ID・hashから計算し、physical pathを除外。defaultはtrainのみ。split='train' aliasとmaxgen0限定はscaler由来検査に使える。

ensure_block_completeはCaseStoreの固定block case一覧、schema/split、case ID一致、gen0または0+1の過不足、状態時刻/行数、artifact ID/SHA、未完了/失敗の有無を検査する。これ自体は配列をloadしない。immutable catalogが参照解決し、後段Datasetがケースごとに実配列を読む。長さはcase_store.contract.duration_secを用い、6000秒をtinyfixtureへ無断固定しない。

## 限定検査

所有2 PythonファイルAST成功。専用人工metadata/helper単体の最終結果 **24 passed in0.10s**。検査記録は_checks/blockwise_v4/block_data_units.xml。

実process/native/stage/model fittingをtrapした状態で、旧case/偽装artifactのload未実行、SQL block限定、gen0/0+1、validation参照、再走査回数、path移動、duplicate/破損schema/length/hash、missing/extra/unfinished、元metadata不変を確認。ケース抽選や本番dataは生成していない。親の統合検査は別途必要。
