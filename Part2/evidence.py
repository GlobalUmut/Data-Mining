"""Additional training experiments and a retrospective inspection scenario."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression

root = Path(__file__).resolve().parent
data = root.parent / "archive/CMaps"
out = root / "results"


def write(name, header, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def audit(a):
    keys = np.unique(a[:, :2], axis=0)
    return [len(a), len(np.unique(a[:, 0])), np.isnan(a).sum(),
            np.isinf(a).sum(), len(a)-len(keys)]


train, test = [np.loadtxt(data / f"{s}_FD001.txt") for s in ("train", "test")]
write("quality.csv", "split rows engines missing infinite duplicate_keys",
      [[s, *audit(a)] for s, a in zip(["train", "test"], [train, test])])
ids, counts = np.unique(train[:, 0], return_counts=True)
rul = np.repeat(counts, counts) - train[:, 1]
# Reproduce the exact benchmark snapshot for each engine.
idx = counts.cumsum()-counts + np.random.default_rng(42).integers(0, counts-1)
features = {"Cycle": [1], "+ Ps30": [1, 15], "+ T50": [1, 8], "+ Both": [1, 15, 8]}
rows = []
for label, cols in features.items():
    x = train[:, cols]
    pred = np.full(len(train), np.nan)
    for fit, val in GroupKFold(5).split(x, rul, train[:, 0]):
        model = LinearRegression().fit(x[fit], rul[fit])
        pred[val] = model.predict(x[val]).clip(min=0)
    err = pred[idx] - rul[idx]
    rows.append([label, abs(err).mean(), np.sqrt(np.mean(err**2))])
write("features.csv", "linear_inputs validation_MAE validation_RMSE", rows)
with (out / "validation.csv").open() as f:
    benchmark = list(csv.DictReader(f))
np.testing.assert_allclose([rows[0][1], rows[-1][1]],
                           [float(r["validation_MAE"]) for r in benchmark[:2]])

# Labels are used only to score the frozen predictions.
p = np.genfromtxt(out / "predictions.csv", delimiter=",", names=True)
np.testing.assert_array_equal(p["engine"], ids)
np.testing.assert_array_equal(p["true_RUL"], np.loadtxt(data / "RUL_FD001.txt"))
near = p["true_RUL"] <= 30
risk = []
for name in ("Cycle_only", "Cycle__sensors", "Tree_depth_6"):
    flag = p[name] <= 30
    hit, miss = sum(flag & near), sum(~flag & near)
    extra, clear = sum(flag & ~near), sum(~flag & ~near)
    assert hit + miss + extra + clear == len(p)
    risk.append([name, hit, miss, extra, clear, hit/(hit+miss),
                 hit/(hit+extra) if hit+extra else "undefined"])
write("inspection.csv", "model hits missed false_alerts correct_negatives recall precision", risk)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for ax, col, label in zip(axes, [15, 8], ["Ps30", "T50"]):
    # One reading per surviving engine at each exact remaining-life value.
    grid = np.arange(150, -1, -5)
    lo, mid, hi = np.array([np.percentile(train[rul == t, col], [25,50,75])
                            for t in grid]).T
    ax.fill_between(grid, lo, hi, color="#c2e6e3", label="Middle 50%")
    ax.plot(grid, mid, color="#125674", label="Median")
    ax.set(xlim=(150,0), xlabel="Remaining cycles to failure", ylabel=label)
    ax.legend(frameon=False)
fig.suptitle("FD001 training engines approaching failure")
fig.savefig(out / "signals.png", dpi=160)
