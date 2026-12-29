# LLM演習 課題1・2 実験コード

1. `bash setup.sh` のあと `source .venv/bin/activate`
2. `python -m unittest test_eval`（評価コードのテスト）
3. 課題1：`python eval1.py` → `python sum1.py`
4. 課題2：`python train2.py 1`、`2`、`3`（並列実行可） → `python sum2.py`
5. `python build_report.py`（図表とレポートのHTML）

- `plan.md`：実行前に記録した計画と仮説
- `own_codes.txt`：TinyCodes にない評価用コード30件
- `results/`：全応答と学習中の記録
- 課題1の `eval1.py` は、計画の記録後に未学習の単語2語を差し替えた（banana、window がSFTのデータに含まれていたため pillow、lantern に変更。結果が出る前の変更）
- `AI利用記録.md`：AIとの対話の要点と分担
