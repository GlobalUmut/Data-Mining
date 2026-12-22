"""FD001 remaining life experiments. Run with Python 3.12."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold

root = Path(__file__).resolve().parent
data = root.parent / "archive" / "CMaps"
out = root / "results"
out.mkdir(exist_ok=True)


def save(name, header, rows):
    np.savetxt(out / (name + ".csv"), rows, delimiter=",", header=header,
               comments="", fmt="%s")


def load(split):
    a = np.loadtxt(data / f"{split}_FD001.txt")
    assert a.shape[1] == 26 and np.isfinite(a).all()
    ids, counts = np.unique(a[:, 0], return_counts=True)
    assert np.array_equal(ids, np.arange(1, 101))
    assert np.array_equal(a[:, 0], np.repeat(ids, counts))
    assert np.array_equal(a[:, 1], np.concatenate([np.arange(1, n+1) for n in counts]))
    # Five metadata columns precede sensor 1. Ps30 is sensor 11, T50 sensor 4.
    return a[:, 0], a[:, [1, 15, 8]], counts


def scores(y, pred):
    error = pred - y
    return np.mean(abs(error)), np.sqrt(np.mean(error**2))


groups, X, lengths = load("train")
y = np.repeat(lengths, lengths) - X[:, 0]
stats = []
for name, col in zip(["cycle", "Ps30", "T50"], X.T):
    low, high = np.percentile(col, [25, 75])
    margin = 1.5 * (high - low)
    flags = (col < low-margin) | (col > high+margin)
    stats.append([name, col.mean(), col.std(), col.var(), col.min(), col.max(), flags.sum()])
save("audit", "feature,mean,std,variance,min,max,IQR_flags", stats)

models = {
    "Cycle only": (LinearRegression(), 1),
    "Cycle + sensors": (LinearRegression(), 3),
    **{f"Tree depth {d}": (DecisionTreeRegressor(max_depth=d, random_state=42), 3)
       for d in (3, 6, 12)}
}
# One reproducible pre-failure snapshot per engine, shared by all candidates.
rng = np.random.default_rng(42)
snapshot = np.cumsum(lengths) - lengths + rng.integers(0, lengths-1)
folds = list(GroupKFold(5).split(X, y, groups))
validation = []
for name, (model, k) in models.items():
    predictions = np.full(100, np.nan)
    fit_errors = []
    for train, valid in folds:
        assert not np.intersect1d(groups[train], groups[valid]).size
        model.fit(X[train, :k], y[train])
        for rows, training in [(train, True), (valid, False)]:
            mask = np.isin(snapshot, rows)
            idx = snapshot[mask]
            p = model.predict(X[idx, :k]).clip(min=0)
            if training:
                fit_errors.extend(abs(p-y[idx]))
            else:
                predictions[mask] = p
    assert np.isfinite(predictions).all()
    validation.append([name, np.mean(fit_errors), *scores(y[snapshot], predictions)])
save("validation", "model,fit_MAE,validation_MAE,validation_RMSE", validation)
winner = min(validation, key=lambda row: row[2])[0]
print("Selected by validation MAE:", winner)

_, test, counts = load("test")
last = test[np.cumsum(counts)-1]
truth = np.loadtxt(data / "RUL_FD001.txt")
assert truth.shape == (100,) and np.isfinite(truth).all() and (truth >= 0).all()
results, estimates = [], {}
for name, (model, k) in models.items():
    model.fit(X[:, :k], y)
    p = model.predict(last[:, :k]).clip(min=0)
    estimates[name] = p
    results.append([name, *scores(truth, p), np.mean(p-truth), sum(p-truth > 10)])
    print(name, np.round(results[-1][1:], 2))
save("test", "model,MAE,RMSE,bias,over_by_more_than_10", results)
save("predictions", "engine,cycle,true_RUL," + ",".join(models),
     np.column_stack([np.arange(1,101), last[:,0], truth, *estimates.values()]))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
i = np.arange(len(models))
for j, label, color in [(1, "Fit", "#7cbac1"), (2, "Validation", "#23496b")]:
    ax.barh(i+(j-1.5)*.36, [r[j] for r in validation], .35, label=label, color=color)
ax.set(yticks=i, yticklabels=list(models), xlabel="Mean absolute error (cycles)",
       title="Five folds grouped by engine")
ax.invert_yaxis()
ax.legend(loc="lower right")
p = estimates[winner]
limit = max(max(p), max(truth))+5
bx.plot([0,limit], [0,limit], "--", color="gray")
bx.scatter(truth, p, color="#087d78", alpha=.7)
bx.set(xlabel="Actual remaining cycles", ylabel="Predicted remaining cycles",
       title=f"Test endpoints | {winner}", xlim=(0,limit), ylim=(0,limit))
fig.savefig(out / "comparison.png", dpi=180)
