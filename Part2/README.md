# FD001 experiment notes

From this folder with Python 3.12 in a virtual environment, run
`python -m pip install -r requirements.txt` then `python experiment.py`.
Keep train_FD001.txt, test_FD001.txt and RUL_FD001.txt in ../archive/CMaps.
The script replaces the derived files in results on each run.

- Check audit.csv for population statistics. Retain extreme readings because degradation may produce genuine extremes. Invalid sequences and nonfinite inputs stop the run.
- Compare the two linear rows to isolate the added value of Ps30 and T50. Tree rows also change the algorithm.
- Fit on every training cycle. Compare fit and validation errors on one seeded, randomly selected pre-failure cycle per engine. These simulated endpoints may differ from NASA truncation. Part 1 selected sensors using all training engines, so validation is conditional on that earlier exploration.
- Select the lowest five-fold validation MAE before scoring the official endpoints. Compare depths 6 and 12 for overfitting. Preserve this test run as a benchmark if exploring further.
- Positive bias means predicted life exceeds actual life. The 10-cycle flag illustrates Part 1's example and has no operational approval. Check points above the diagonal against predictions.csv.
- For the demo, explain why engine IDs define folds, why final lifetime never enters X, and how a late inspection differs from an early one.

## Submission checklist
One Word document, target 1,500 words. Address question design (20%), program design (40%), and insights (40%). Include evidence, limitations and ethical consequences. Include code in the appendix or follow the brief's separate code instructions.

