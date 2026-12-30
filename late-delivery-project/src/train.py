import json, joblib, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, shap
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from src.data import generate, build_table
from src.pipeline import build, RAW
from src.drift import reference, check

# Assumed cost matrix in INR (fictional business): a flagged shipment costs one check call/reroute.
COST_FLAG, COST_MISS = 100, 500

def cost(y, p, t):
    flag = p >= t
    return float((COST_FLAG*flag + COST_MISS*(~flag & (y == 1))).mean())

def main():
    tables = generate()
    rows = sum(len(t) for t in tables)
    df = build_table(*tables)
    n = len(df)
    tr, va, te = df.iloc[:int(.7*n)], df.iloc[int(.7*n):int(.85*n)], df.iloc[int(.85*n):]
    X, y = tr[RAW], tr.late
    sub = slice(None, None, 3)  # every third training row, still in time order
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
        "random_forest": RandomForestClassifier(60, max_depth=12, min_samples_leaf=20,
                                                class_weight="balanced", random_state=0),
        "lightgbm": LGBMClassifier(class_weight="balanced", random_state=0, verbose=-1)}
    scores, fitted = {}, {}
    for name, m in models.items():
        fitted[name] = build(m).fit(X.iloc[sub], y.iloc[sub])
        scores[name] = ap(va.late, fitted[name].predict_proba(va[RAW])[:, 1])
        print(name, round(scores[name], 4), flush=True)
    best = max(scores, key=scores.get)
    space = {"logistic": {"model__C": np.logspace(-3, 2, 30)},
             "random_forest": {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [10, 50, 100]},
             "lightgbm": {"model__n_estimators": [100, 200, 400], "model__learning_rate": [.02, .05, .1],
                          "model__num_leaves": [15, 31, 63], "model__min_child_samples": [20, 100, 300]}}
    search = RandomizedSearchCV(build(models[best]), space[best], n_iter=10, cv=TimeSeriesSplit(3),
                                scoring="average_precision", random_state=0)
    search.fit(X.iloc[sub], y.iloc[sub])
    model = search.best_estimator_.fit(X, y)

    pv = model.predict_proba(va[RAW])[:, 1]
    grid = np.linspace(.01, .99, 99)
    thr = float(grid[np.argmin([cost(va.late.values, pv, t) for t in grid])])
    pt = model.predict_proba(te[RAW])[:, 1]
    yt = te.late.values
    base = min(cost(yt, pt, 0), cost(yt, pt, 1.01))  # better of "flag all" and "flag none"
    model_cost = cost(yt, pt, thr)
    metrics = {"total_rows": rows, "shipments": n, "late_rate": float(df.late.mean()),
        "validation_pr_auc": scores, "best_model": best,
        "best_params": {k: float(v) for k, v in search.best_params_.items()},
        "test_pr_auc": float(ap(yt, pt)), "test_roc_auc": float(roc_auc_score(yt, pt)),
        "test_precision": float(precision_score(yt, pt >= thr)), "test_recall": float(recall_score(yt, pt >= thr)),
        "flag_rate": float((pt >= thr).mean()), "threshold": thr,
        "cost_flag_all": cost(yt, pt, 0), "cost_flag_none": cost(yt, pt, 1.01),
        "cost_model": model_cost, "saving_vs_best_baseline": 1 - model_cost/base,
        "drift_psi_test": check(te, reference(tr))}
    json.dump(metrics, open("reports/metrics.json", "w"), indent=2)

    Z = model[:-1].transform(te[RAW].sample(1000, random_state=0))
    names = [c.split("__")[1] for c in model.named_steps["pre"].get_feature_names_out()]
    sv = shap.Explainer(model[-1], Z[:200])(Z) if best == "logistic" else shap.TreeExplainer(model[-1])(Z)
    if sv.values.ndim == 3: sv = sv[:, :, 1]
    sv.feature_names = names
    shap.plots.beeswarm(sv, show=False, max_display=10)
    plt.tight_layout(); plt.savefig("reports/shap_global.png", dpi=130)
    joblib.dump({"model": model, "threshold": thr, "reference": reference(tr),
                 "names": names, "background": Z[:200]}, "models/model.joblib", compress=3)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
