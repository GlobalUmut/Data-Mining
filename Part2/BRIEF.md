# Brief review and presentation checklist

Use these as prompts for your own report. The grading weights come from the CENG463/ADS565 Part 2 brief.

## Question design (20%)

- Identify who acts on a prediction. Maintenance planners schedule inspections, engineers review evidence, and operations teams absorb downtime. Who should have authority to defer an inspection?
- Primary question from Part 1 — how much does adding Ps30 and T50 to cycle count change remaining useful life error on unseen engines? Compare linear models so the algorithm stays fixed.
- Follow-up — if predicted life of 30 cycles or less triggered review, how many engines actually within that window would be missed? This is an illustrative retrospective scenario. No operational threshold has been approved.

## Program design (40%)

| Evidence | What to demonstrate |
|---|---|
| [Quality](results/quality.csv) and [input statistics](results/audit.csv) | Show the engine-cycle key, missing counts, population spread and IQR flags. Why could removing extremes erase late degradation? |
| [Sensor profiles](results/signals.png) | Read from left to right toward failure. Each point summarizes engines observed at that remaining life. Longer-lived engines contribute at more distant horizons. Failure time is available for training analysis only. |
| [Feature comparison](results/features.csv) | Every row includes cycle. Compare each sensor alone and both together using identical engine folds and cutoffs. |
| [Validation](results/validation.csv) and [fit chart](results/comparison.png) | Contrast depths 3, 6 and 12. Identify the widening fit gap. Explain why a linear trend may miss the late sensor rise. |
| [Repeated cutoffs](results/diagnostics.png) | Distinguish the single seeded benchmark from 30 draws. Smoothing was exploratory. No window was chosen using test outcomes. |
| [Official test](results/test.csv) | Define MAE, RMSE and signed bias in cycles. Explain why the larger errors matter. |

## Story and insights (40%)

1. Show the linear comparison and bootstrap printed by run_all.py. Why does a smaller average error coexist with more overestimates above ten cycles?
2. Open [inspection counts](results/inspection.csv). A hit means both actual and predicted life are at most 30 cycles. The depth-6 model flags 17 engines, including 16 of the 25 near failure. Ask which matters more to each stakeholder, nine misses or one false alert. A miss depends on crossing 30, whereas [risk](results/risk.csv) counts errors above ten cycles. The counts need not agree.
3. Discuss acceptable miss rates and review capacity with planners. Avoid assigning a cost or safety target without evidence. Consider who bears the consequences of delayed inspection versus avoidable downtime.
4. Explain why FD001's one operating condition and one fault mode limit transfer. Propose an independent evaluation on other conditions and fault modes with results separated by scenario. Keep this exercise retrospective.

## Remaining student deliverables

- Write one Word document in your own words. Target 1,500 words within the brief's 10% tolerance. Tables and images are excluded. Caption the selected outputs, cite data and reused work, and include source code in the appendix or use the permitted code submission route.
- Rehearse explaining one engine prediction, the data checks and the validation split. Confirm demonstration and Blackboard dates with the instructor.
