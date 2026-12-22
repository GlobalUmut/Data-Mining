# FD001 experiment notes

From this folder with Python 3.12 in a virtual environment, run
`python -m pip install -r requirements.txt` then `python run_all.py` to regenerate all results.
Keep train_FD001.txt, test_FD001.txt and RUL_FD001.txt in ../archive/CMaps.
The script replaces the derived files in results on each run.

- Check audit.csv for population statistics. Retain extreme readings because degradation may produce genuine extremes. Invalid sequences and nonfinite inputs stop the run.
- Compare the two linear rows to isolate the added value of Ps30 and T50. Tree rows also change the algorithm.
- Fit on every training cycle. Compare fit and validation errors on one seeded, randomly selected pre-failure cycle per engine. These simulated endpoints may differ from NASA truncation. Part 1 selected sensors using all training engines, so validation is conditional on that earlier exploration.
- Select the lowest five-fold validation MAE before scoring the official endpoints. Compare depths 6 and 12 for overfitting. Preserve this test run as a benchmark if exploring further.
- Positive bias means predicted life exceeds actual life. The 10-cycle flag illustrates Part 1's example and has no operational approval. Check points above the diagonal against predictions.csv.
- For the demo, explain why engine IDs define folds, why final lifetime never enters X, and how a late inspection differs from an early one.

See the [rubric and evidence checklist](BRIEF.md) for the stakeholder scenario, input checks and individual sensor experiments. The new outputs require the full run above.

## Submission checklist
One Word document, target 1,500 words. Address question design (20%), program design (40%), and insights (40%). Include evidence, limitations and ethical consequences. Include code in the appendix or follow the brief's separate code instructions.


## Demo sequence

1. From Part2 run `python run_all.py`. The raw NASA C-MAPSS FD001 files are external inputs. Compare the linear rows in results/test.csv. The paired bootstrap resamples the 100 engine-level differences 10,000 times. The 95% interval measures test-sample uncertainty for fixed models, excluding retraining uncertainty.
2. Open [comparison](results/comparison.png). Explain why a lower fit error at depth 12 does not justify choosing it. Trace a point above the diagonal to predictions.csv.
3. Open [diagnostics](results/diagnostics.png). The left plot reuses the five folds and changes the simulated observation cutoff 30 times. These draws share engines. They are not 30 independent datasets. Only current and earlier readings enter each average. A five-cycle window improves average validation MAE by just 0.34 cycles. Keep the original test benchmark unchanged.
4. On the right, inspect the 25 engines with at most 30 cycles left. Twelve predictions exceed actual life by more than 10 cycles. Discuss the consequences for inspection timing and what independent fleet evidence would be needed. Both thresholds are illustrative.

## Follow-up experiment on missed reviews

Run `python run_all.py` or, after the benchmark, `python alerts.py`.
See the [comparison chart](results/alerts.png), [metrics and cutoffs](results/alerts.csv)
and [engine flags](results/alert_cases.csv) where 1 means review.

The event stays fixed at actual life of 30 cycles or less. Tree6 reuses the original inputs.
ExtraTrees estimates remaining cycles. Logistic regression scores the event directly.
Both new models use cycle, 14 current sensor readings and their trailing averages over
up to ten cycles within each engine. Changes include both features and algorithm.

Fixed rules alert at predicted life at most 30 or logistic score at least 0.5.
For each high-recall rule, choose the strictest cutoff reaching 95% recall on
out-of-fold training predictions from five engine groups. Among those rules
choose the fewest false alerts. This exploratory target prioritizes avoiding misses.
Validation counts include every pre-failure cycle, so repeated rows are correlated
and longer runs contribute more negatives. These are tuning results.

On the 100 previously studied test endpoints, the selected logistic rule flagged
27 engines (22 hits, 5 false alerts), missing engines 18, 37 and 41. The original
rule flagged 17 (16 hits, 1 false alert). Relaxing the original tree threshold
caught 23 but flagged 12 extra engines incorrectly. Compare review capacity and
miss costs before choosing any policy. The logistic score does not estimate cycles.
ExtraTrees lowered MAE from 21.97 to 20.83 but raised RMSE from 27.76 to 29.19.

The same test set informed the earlier investigation. Evaluate on independent
engines before claiming generalization. These retrospective counts do not measure
advance warning time or repeated alarm burden and are not operational guidance.

## Investigating engines 18, 37 and 41

Run `python investigate.py` after alerts.py or use run_all.py.
[Score trajectories](results/misses.png) show the last 30 observations.
[Logit contributions](results/miss_diagnosis.csv) compare each original endpoint
with the mean training input at the same true remaining life. Multiply each
standardized feature difference by its fitted coefficient, combining each
sensor's current and 10-cycle terms. These are model explanations, not
physical causes. True remaining life is used for this diagnostic after scoring.

All three scores fell below 0.13262. Sensors 9, 14 and 11 contributed the
largest downward differences for each engine. Combined sensor contributions
were -4.69, -5.27 and -7.37 log-odds respectively. Cycle contributed positively.
A level that looks healthy across engines can hide change within one engine.

[Comparison](results/history.csv) and [endpoint scores](results/case_scores.csv)
use five engine folds and logistic regression. Let M be the trailing 10-cycle
sensor mean. Sensor-only uses M. Relative adds M minus the first 20 readings'
mean. Trend adds M minus the trailing 40 mean to M. History includes both
differences and the trailing 5 mean minus M. Smoothed uses 5 and 20 means.
Short windows use only available observations. New variants omit cycle and raw
readings. The script checks isolated prefixes against direct calculations.

Use each candidate's cutoff at the original 1,074 false-positive validation
cycles and select by fewest missed positive cycles before test scoring.
History missed 2 of 3,000 versus 150 originally. Repeated cycles are correlated.
On 100 previously examined endpoints, history and trend each caught 25 of 25
with 3 false positives. History flagged engines 58, 77 and 91 with 37, 34
and 38 cycles left. Cutoffs vary by model. Scores are not calibrated risk
estimates. A matched validation budget cannot guarantee a future false-alert
limit. Validate on fresh engines before drawing deployment conclusions.
