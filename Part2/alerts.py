"""Compare 30-cycle alerts. Choose cutoffs before loading test endpoints."""
import csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

root = Path(__file__).resolve().parent
data = root.parent / "archive/CMaps"
out = root / "results"
target = .95


def inputs(a):
    # Current readings and trailing means of 14 varying FD001 sensors.
    raw = a[:, 4 + np.array([2,3,4,7,8,9,11,12,13,14,15,17,20,21])]
    end = np.arange(1, len(a)+1)
    n = np.minimum(a[:, 1].astype(int), 10)
    assert np.all(a[end-n, 0] == a[:, 0])
    sums = np.vstack([np.zeros(raw.shape[1]), raw.cumsum(axis=0)])
    avg = (sums[end] - sums[end-n]) / n[:, None]
    return np.column_stack([a[:, 1], raw, avg])


def scores(model, x, classifier):
    # Larger scores always indicate greater urgency.
    return model.predict_proba(x)[:, 1] if classifier else -model.predict(x)


def metrics(actual, alert):
    hits = int(sum(actual & alert))
    misses = int(sum(actual & ~alert))
    extra = int(sum(~actual & alert))
    return [hits, misses, extra, hits/(hits+misses), hits/max(1,hits+extra)]


train = np.loadtxt(data / "train_FD001.txt")
group = train[:, 0]
_, counts = np.unique(group, return_counts=True)
life = np.repeat(counts, counts) - train[:, 1]
# Official endpoints stop before failure. Exclude failure rows from cutoff selection.
valid = life > 0
near = life <= 30
models = {
    "Tree6": DecisionTreeRegressor(max_depth=6, random_state=42),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=80, min_samples_leaf=5,
                                      random_state=42, n_jobs=2),
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
}
folds = list(GroupKFold(5).split(train, life, group))
rules = []
for name, model in models.items():
    binary = name == "Logistic"
    x = train[:, [1, 15, 8]] if name == "Tree6" else inputs(train)
    y = near if binary else life
    oof = np.full(len(train), np.nan)
    for fit, val in folds:
        assert not np.intersect1d(group[fit], group[val]).size
        model.fit(x[fit], y[fit])
        oof[val] = scores(model, x[val], binary)
    assert np.isfinite(oof).all()
    positive = np.sort(oof[valid & near])[::-1]
    cutoff = positive[int(np.ceil(target*len(positive)))-1]
    for rule, threshold in [("fixed", .5 if binary else -30), ("high_recall", cutoff)]:
        row = metrics(near[valid], oof[valid] >= threshold)
        rules.append([name, rule, threshold, *row])
    model.fit(x, y)

chosen = min((r for r in rules if r[1] == "high_recall"), key=lambda r: r[5])
print("Selected by fewest validation false alerts at 95% recall:", chosen)
test = np.loadtxt(data / "test_FD001.txt")
last = np.r_[test[1:, 0] != test[:-1, 0], True]
base = np.genfromtxt(out / "predictions.csv", delimiter=",", names=True)
np.testing.assert_array_equal(test[last, :2], np.c_[base["engine"], base["cycle"]])
truth = base["true_RUL"]
actual = truth <= 30
detail = [base["engine"], truth]
labels = ["engine", "true_RUL"]
with (out / "alerts.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["model","rule","cutoff","selected"] +
                    [s+"_"+m for s in ("validation","test")
                     for m in ("hits","missed","false_alerts","recall","precision")] +
                    ["test_MAE","test_RMSE"])
    for r in rules:
        name, rule, threshold = r[:3]
        binary = name == "Logistic"
        x = test[:, [1,15,8]] if name == "Tree6" else inputs(test)
        score = scores(models[name], x[last], binary)
        if name == "Tree6":
            np.testing.assert_allclose(-score, base["Tree_depth_6"])
        alert = score >= threshold
        detail.append(alert.astype(int))
        labels.append(name+"_"+rule)
        error = -score-truth
        regression = ["",""] if binary else [abs(error).mean(), np.sqrt(np.mean(error**2))]
        writer.writerow([name, rule, threshold if binary else -threshold, r is chosen,
                         *r[3:], *metrics(actual, alert), *regression])
np.savetxt(out / "alert_cases.csv", np.column_stack(detail), fmt="%d",
           delimiter=",", header=",".join(labels), comments="")

# Show the cost of increasing recall alongside the number of misses.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with (out / "alerts.csv").open() as f:
    records = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
positions = np.arange(len(records))
for offset, field, label, color in [(-.18,"test_missed","Missed cases","#ae4427"),
                                     (.18,"test_false_alerts","False alerts","#166977")]:
    bars = ax.barh(positions+offset, [int(r[field]) for r in records], .34,
                   color=color, label=label)
    ax.bar_label(bars, padding=4)
ax.set(yticks=positions, yticklabels=[r["model"]+" / "+r["rule"].replace("_"," ")
                                      for r in records], xlim=(0,14),
       xlabel="Engines (100 test endpoints)", title="Review alerts for engines within 30 cycles of failure")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1, -.01))
fig.savefig(out / "alerts.png", dpi=160)
