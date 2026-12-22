"""Run after experiment.py. No new model is tuned against official test labels."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

root = Path(__file__).resolve().parent
out = root / "results"
a = np.loadtxt(root.parent / "archive/CMaps/train_FD001.txt")
ids, sizes = np.unique(a[:, 0], return_counts=True)
assert np.array_equal(ids, np.arange(1, 101))
starts = sizes.cumsum() - sizes
cycle = a[:, 1]
assert np.array_equal(cycle, np.arange(len(a)) - np.repeat(starts, sizes) + 1)
y = np.repeat(sizes, sizes) - cycle
sensors = a[:, [15, 8]]


def smooth(window):
    # Prefix sums reset logically at the start of each engine.
    end = np.arange(len(a)) + 1
    count = np.minimum(cycle.astype(int), window)
    sums = np.vstack([np.zeros(2), sensors.cumsum(axis=0)])
    result = (sums[end] - sums[end-count]) / count[:, None]
    for start in starts:
        for n in (1, window, window+1):
            np.testing.assert_allclose(result[start+n-1],
                                       sensors[start+max(0,n-window):start+n].mean(axis=0))
    return result


# Use identical snapshots for every window. Repeats measure cutoff sensitivity.
snap = starts + np.random.default_rng(42).integers(0, sizes-1, size=(30, len(ids)))
windows = [1, 5, 10, 20]
errors = []
for w in windows:
    X = np.column_stack([cycle, sensors if w == 1 else smooth(w)])
    pred = np.full(len(a), np.nan)
    for tr, val in GroupKFold(5).split(X, y, a[:, 0]):
        tree = DecisionTreeRegressor(max_depth=6, random_state=42)
        tree.fit(X[tr], y[tr])
        pred[val] = tree.predict(X[val])
    assert np.isfinite(pred).all()
    errors.append(abs(pred[snap]-y[snap]).mean(axis=1))
errors = np.array(errors)
np.savetxt(out / "cutoffs.csv", errors.T, delimiter=",", fmt="%.5f",
           header="raw,mean5,mean10,mean20", comments="")
print("Average validation MAE", errors.mean(axis=1))

# Paired bootstrap of the original linear comparison, one pair per test engine.
table = np.loadtxt(out / "predictions.csv", delimiter=",", skiprows=1)
assert np.array_equal(table[:, 0], ids)
truth, baseline, linear, tree6 = table[:, [2, 3, 4, 6]].T
gain = abs(baseline-truth) - abs(linear-truth)
samples = np.random.default_rng(17).choice(gain, (10000, len(ids))).mean(axis=1)
print("Linear MAE reduction and 95% interval", gain.mean(), np.percentile(samples, [2.5,97.5]))
risk = []
for lo, hi in [(0,30), (31,60), (61,np.inf)]:
    diff = (tree6-truth)[(truth >= lo) & (truth <= hi)]
    risk.append([len(diff), abs(diff).mean(), diff.mean(), sum(diff > 10)])
print("Count, MAE, bias, over by >10", np.array(risk))
np.savetxt(out / "risk.csv", np.column_stack([[0,31,61], risk]), delimiter=",", fmt="%g",
           header="minimum_RUL,n,MAE,bias,over10", comments="")

fig, (left, right) = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
left.boxplot(errors.T, tick_labels=["Raw","5","10","20"], patch_artist=True,
             boxprops={"facecolor":"#8ad1ca"}, medianprops={"color":"#163651"})
left.set(title="Validation across 30 cutoff draws", xlabel="Trailing window (cycles)",
         ylabel="Mean absolute error (cycles)")
for i, (n, _, _, count) in enumerate(risk):
    right.bar(i, 100*count/n, color="#b95136")
    right.text(i, 100*count/n+2, f"{count}/{n}", ha="center")
right.set(xticks=range(3), xticklabels=["0–30","31–60","61+"], ylim=(0,110),
          title="Depth 6 test overestimates above 10 cycles",
          ylabel="Engines in group (%)", xlabel="Actual remaining cycles")
fig.savefig(out / "diagnostics.png", dpi=160)

