"""Compare history features under a fixed out-of-fold false-positive budget."""
import csv
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
out = root / "results"
data = root.parent / "archive/CMaps"
sensors = np.array([2,3,4,7,8,9,11,12,13,14,15,17,20,21])


def features(a):
    raw = a[:, 4+sensors]
    cycle = a[:, 1].astype(int)
    end = np.arange(1, len(a)+1)
    start = end-cycle
    assert np.all(a[start,0] == a[:,0])
    sums = np.vstack([np.zeros(len(sensors)), raw.cumsum(axis=0)])

    def mean(w):
        n = np.minimum(cycle, w)
        return (sums[end]-sums[end-n])/n[:,None]

    n = np.minimum(cycle, 20)
    early = (sums[start+n]-sums[start])/n[:,None]
    ten = mean(10)
    return {"original": np.c_[cycle,raw,ten],
            "sensor_only": ten,
            "relative": np.c_[ten, ten-early],
            "history": np.c_[ten, ten-early, ten-mean(40), mean(5)-ten],
            "trend": np.c_[ten, ten-mean(40)],
            "smoothed": np.c_[mean(5), mean(20)]}


train = np.loadtxt(data / "train_FD001.txt")
groups = train[:,0]
_, lengths = np.unique(groups, return_counts=True)
life = np.repeat(lengths,lengths)-train[:,1]
y = life <= 30
folds = list(GroupKFold(5).split(train,y,groups))
models = {}
rules = []
for name,x in features(train).items():
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = np.full(len(train),np.nan)
    for fit,val in folds:
        model.fit(x[fit],y[fit])
        scores[val] = model.predict_proba(x[val])[:,1]
    assert np.isfinite(scores).all()
    if name == "original":
        positive = np.sort(scores[y & (life>0)])[::-1]
        threshold = positive[int(np.ceil(.95*len(positive)))-1]
        budget = int(sum((scores>=threshold) & ~y))
    else:
        threshold = np.sort(scores[~y])[::-1][budget-1]
    fp = sum((scores>=threshold) & ~y)
    assert fp <= budget
    rules.append([name,threshold,sum((scores<threshold) & y & (life>0)),fp])
    models[name] = model.fit(x,y)

best = min(rules,key=lambda r:r[2])[0]
print("Training selection",best)
test = np.loadtxt(data / "test_FD001.txt")
last = np.r_[test[1:,0]!=test[:-1,0],True]
truth = np.loadtxt(data / "RUL_FD001.txt")
actual = truth<=30
xs = features(test)
baseline = np.genfromtxt(out/"alert_cases.csv",delimiter=",",names=True)
np.testing.assert_array_equal(test[last,0],baseline["engine"])
np.testing.assert_array_equal(truth,baseline["true_RUL"])
detail = [test[last,0],truth]
for r in rules:
    name,cut = r[:2]
    score = models[name].predict_proba(xs[name])[:,1]
    detail.append(score[last])
    flag = score[last]>=cut
    if name=="original":
        np.testing.assert_array_equal(flag,baseline["Logistic_high_recall"])
    r.extend([name==best,sum(~flag & actual),sum(flag & ~actual),sum(flag & actual)/sum(actual)])
    print(r, "misses",np.where(~flag & actual)[0]+1)
with (out/"history.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("variant cutoff validation_misses validation_false selected test_misses test_false recall".split())
    w.writerows(rules)
np.savetxt(out/"case_scores.csv",np.column_stack(detail),delimiter=",",
           header="engine,rul,"+",".join(models),comments="",fmt="%.12g")

# Exact decomposition of the original logistic logit relative to matched training rows.
model = models["original"]
z = model[0].transform(xs["original"])
zt = model[0].transform(features(train)["original"])
coef = model[1].coef_[0]
score = model.predict_proba(xs["original"])[:,1]
cases = np.flatnonzero(last)[actual & ~baseline["Logistic_high_recall"].astype(bool)]
diagnosis = []
for i in cases:
    t = int(truth[int(test[i,0])-1])
    delta = (z[i]-zt[life==t].mean(axis=0))*coef
    effects = delta[1:15]+delta[15:]
    diagnosis.append([int(test[i,0]),int(test[i,1]),t,score[i],delta[0],effects.sum(),*effects])
np.savetxt(out/"miss_diagnosis.csv",diagnosis,delimiter=",",fmt="%.9g",comments="",
           header="engine,cycle,rul,original_score,cycle_delta,sensor_delta,"+
                  ",".join(f"s{j}" for j in sensors))

# Recompute the selected inputs directly from isolated prefixes, including short histories.
for engine in np.unique(test[:,0]):
    ix = np.where(test[:,0]==engine)[0]
    for size in [1,5,10,20,40,len(ix)]:
        prefix = ix[:size]
        raw = test[prefix][:,4+sensors]
        avg = raw[-10:].mean(axis=0)
        expected = np.r_[avg, avg-raw[:20].mean(axis=0),
                         avg-raw[-40:].mean(axis=0),raw[-5:].mean(axis=0)-avg]
        np.testing.assert_allclose(xs["history"][prefix[-1]],expected,atol=1e-7)

# Recount every variant from the exported scores, independently of the fitting loop.
saved = np.genfromtxt(out/"case_scores.csv",delimiter=",",names=True)
for r in rules:
    alert = saved[r[0]]>=r[1]
    assert (sum(~alert & actual),sum(alert & ~actual))==tuple(r[5:7])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
for ax,name in zip(axes,["original",best]):
    cutoff = next(r[1] for r in rules if r[0]==name)
    s = models[name].predict_proba(xs[name])[:,1]
    for i in cases:
        idx = np.arange(i-29,i+1)
        ax.plot(idx-i,s[idx],label=f"Engine {int(test[i,0])}")
    ax.axhline(cutoff,color="#444444",ls="--",label="Alert cutoff")
    ax.set_yscale("log")
    ax.set(title=name.title(),xlabel="Cycles relative to last observation",
           ylabel="Alert score (log scale)",ylim=(1e-6,1.1))
axes[0].legend(fontsize=8,loc="lower left")
fig.savefig(out/"misses.png",dpi=160)
