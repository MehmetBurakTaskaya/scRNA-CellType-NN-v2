"""The verdicts written in the rule before any test prediction (W8-W13), from the stored predictions.

    python scripts/10_analysis.py      -> results/analysis.json

Nothing is fitted or predicted. A: leave-one-donor-out verdict (t interval over the eight donors), level-1
summary, the naive / memory reading with CD45RA and CD45RO protein. B: does Harmony close the cross-protocol
gap. C: pancreas, descriptive. Novelty: distance detector against the probability rule. Learning curve:
does the network pull ahead with more data.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

MAIN = ["logreg", "svm", "mlp"]
SEEDS = P.MLP_SEEDS
T_SUBSETS = ["CD4 Naive", "CD4 TCM", "CD4 TEM", "CD8 Naive", "CD8 TCM", "CD8 TEM"]


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score(df, model, trained, classes=None, true_col="true"):
    if model == "mlp":
        return float(np.mean([P.evaluate(df[true_col], df["mlp_seed%d" % s], trained, classes)["median_f1"] for s in SEEDS]))
    return P.evaluate(df[true_col], df[model], trained, classes)["median_f1"]


def t_interval(d):
    d = np.asarray(d, dtype=float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    lo, hi = m - h, m + h
    verdict = "mlp wins" if lo > 0 else ("baseline wins" if hi < 0 else "tie")
    return {"mean": float(m), "ci_low": float(lo), "ci_high": float(hi), "verdict": verdict,
            "within_equivalence_margin": bool(lo >= -0.02 and hi <= 0.02),
            "mlp_better_in": int((d > 0).sum()), "n": int(len(d))}


def analysis_a():
    folds = {}
    for path in sorted(glob.glob(os.path.join(P.RESULTS, "a", "fold_*.json"))):
        f = jload(path)
        folds[f["donor"]] = f
    if len(folds) < len(P.DONORS):
        return None
    rows, l1_rows, per_class = [], [], {}
    conf = {m: pd.DataFrame(0, index=T_SUBSETS, columns=T_SUBSETS + ["other"]) for m in ("logreg", "mlp")}
    for d, f in folds.items():
        df = pd.read_csv(os.path.join(P.PRED_DIR, "a_%s.csv" % d), dtype=str)
        m = f["metrics"]
        rows.append({"donor": d, **{k: m[k]["median_f1"] for k in ["logreg", "svm", "nearest_centroid", "knn", "mlp"]},
                     "mlp_sd": m["mlp"]["median_f1_sd"], "logreg_C": f["selection"]["logreg_C"],
                     "mlp_config": f["selection"]["mlp_config"], "mlp_epochs": f["selection"]["mlp_epochs"],
                     "n_classes": len(m["logreg"]["classes"])})
        mp = f["l2_to_l1"]
        l1 = df.copy()
        for col in ["logreg", "svm", "nearest_centroid", "knn"] + ["mlp_seed%d" % s for s in SEEDS]:
            l1[col] = l1[col].map(lambda x: mp.get(x, x))
        trained_l1 = sorted(set(mp.values()))
        l1_rows.append({"donor": d, **{k: score(l1, k, trained_l1, true_col="true_l1") for k in ["logreg", "svm", "mlp"]}})
        for k in ["logreg", "svm", "mlp"]:
            for c, v in m[k]["f1"].items():
                per_class.setdefault(k, {}).setdefault(c, []).append(v)
        for k, col in (("logreg", "logreg"), ("mlp", "mlp_seed0")):
            sub = df[df["true"].isin(T_SUBSETS)]
            for t, p in zip(sub["true"], sub[col]):
                conf[k].loc[t, p if p in T_SUBSETS else "other"] += 1
    tab = pd.DataFrame(rows).set_index("donor")
    l1tab = pd.DataFrame(l1_rows).set_index("donor")
    res = {"per_donor": tab.reset_index().to_dict(orient="records"),
           "mean": {k: float(tab[k].mean()) for k in ["logreg", "svm", "nearest_centroid", "knn", "mlp"]},
           "mlp_minus_logreg": t_interval(tab["mlp"] - tab["logreg"]),
           "mlp_minus_svm": t_interval(tab["mlp"] - tab["svm"]),
           "level1": {"per_donor": l1tab.reset_index().to_dict(orient="records"),
                      "mean": {k: float(l1tab[k].mean()) for k in MAIN},
                      "mlp_minus_logreg": t_interval(l1tab["mlp"] - l1tab["logreg"]),
                      "mlp_minus_svm": t_interval(l1tab["mlp"] - l1tab["svm"])},
           "per_class_mean_f1": {k: {c: float(np.mean(v)) for c, v in d.items()} for k, d in per_class.items()},
           "per_class_n_donors": {c: len(v) for c, v in per_class["logreg"].items()},
           "t_subset_confusion": {k: (c.div(c.sum(axis=1), axis=0)).round(3).to_dict(orient="index") for k, c in conf.items()},
           "fit_seconds_median": {k: float(np.median([f["fit_seconds"][k] for f in folds.values()]))
                                  for k in ["logreg", "svm", "nearest_centroid", "knn"]},
           "mlp_fit_seconds_median": float(np.median([np.median([f["fit_seconds"]["mlp_seed%d" % s] for s in SEEDS])
                                                      for f in folds.values()]))}
    res["protein"] = protein_check()
    return res


def protein_check():
    """W13: CD45RA and CD45RO protein (centred log ratio over the 228 antibodies) by level-2 T label."""
    a = P.load_hao()
    names = list(a.uns["adt_names"])
    A = np.log1p(a.obsm["adt"])
    clr = A - A.mean(axis=1, keepdims=True)
    lab = P.labels(a)
    out = {}
    for t in T_SUBSETS:
        m = lab == t
        out[t] = {"n": int(m.sum()), "CD45RA": float(np.median(clr[m, names.index("CD45RA")])),
                  "CD45RO": float(np.median(clr[m, names.index("CD45RO")]))}
    return out


def drop_table(arm):
    trained = {}
    grid = {}
    for tr in P.TRAIN_PROTOCOLS:
        path = os.path.join(P.RESULTS, "b", "%s_%s.json" % (arm, tr))
        if not os.path.exists(path):
            return None
        j = jload(path)
        trained[tr] = j["classes"]
        grid[tr] = j["pairs"]
    rows = []
    for tr in P.TRAIN_PROTOCOLS:
        diag = pd.read_csv(os.path.join(P.PRED_DIR, "b_%s_%s__%s.csv" % (arm, tr, tr)), dtype=str)
        dcls = grid[tr][tr]["metrics"]["logreg"]["classes"]
        for te in P.TRAIN_PROTOCOLS:
            if te == tr:
                continue
            off = pd.read_csv(os.path.join(P.PRED_DIR, "b_%s_%s__%s.csv" % (arm, tr, te)), dtype=str)
            common = sorted(set(dcls) & set(grid[tr][te]["metrics"]["logreg"]["classes"]))
            dd = {m: score(diag, m, trained[tr], common) for m in MAIN}
            oo = {m: score(off, m, trained[tr], common) for m in MAIN}
            rows.append({"train": tr, "test": te, "mean_drop": float(np.mean([dd[m] - oo[m] for m in MAIN])),
                         "model_gap": float(max(oo.values()) - min(oo.values())),
                         "diagonal": dd, "off_diagonal": oo})
    diag_perf = [np.mean([grid[tr][tr]["metrics"][m]["median_f1"] for m in MAIN]) for tr in P.TRAIN_PROTOCOLS]
    cells = {"%s->%s" % (tr, te): {m: grid[tr][te]["metrics"][m]["median_f1"] for m in ["logreg", "svm", "nearest_centroid", "knn", "mlp"]}
             for tr in P.TRAIN_PROTOCOLS for te in P.TEST_PROTOCOLS}
    return {"pairs": rows, "median_drop": float(np.median([r["mean_drop"] for r in rows])),
            "median_model_gap": float(np.median([r["model_gap"] for r in rows])),
            "diagonal_median": float(np.median(diag_perf)), "grid": cells}


def analysis_b():
    pca, har = drop_table("pca"), drop_table("harmony")
    if pca is None or har is None:
        return None
    closes = har["median_drop"] < pca["median_drop"] / 2
    cost = pca["diagonal_median"] - har["diagonal_median"]
    verdict = ("closes the gap" if closes and cost <= 0.02 else
               "closes the gap but costs on the same protocol" if closes else "does not close the gap")
    return {"pca": pca, "harmony": har, "harmony_closes_gap": bool(closes), "diagonal_cost": float(cost),
            "verdict": verdict}


def analysis_c():
    path = os.path.join(P.RESULTS, "c.json")
    if not os.path.exists(path):
        return None
    c = jload(path)
    tab = {s: {k: c[s]["metrics"][k]["median_f1"] for k in ["logreg", "svm", "nearest_centroid", "knn", "mlp"]} for s in c}
    df = pd.DataFrame(tab).T
    return {"per_study": tab, "mean": df.mean().to_dict(),
            "mlp_better_than_logreg_in": int((df["mlp"] > df["logreg"]).sum()),
            "mlp_better_than_svm_in": int((df["mlp"] > df["svm"]).sum()), "n_studies": int(len(df))}


def analysis_novelty():
    out = {}
    for task in ["t_cells", "cd4_t", "cd4_tem"]:
        path = os.path.join(P.RESULTS, "novelty", "%s.json" % task)
        if not os.path.exists(path):
            return None
        out[task] = jload(path)
    wins = sum(out[t]["methods"]["distance"]["separation"] > out[t]["methods"]["logreg"]["separation"] for t in out)
    return {"tasks": out, "distance_beats_probability_in": int(wins),
            "verdict": "distance detector better" if wins >= 2 else "not better"}


def analysis_curve():
    reps = [jload(p) for p in sorted(glob.glob(os.path.join(P.RESULTS, "learning_curve", "repeat_*.json")))]
    if len(reps) < 3:
        return None
    sizes = [r["n"] for r in reps[0]["rows"]]
    diff = {n: [] for n in sizes}
    for rep in reps:
        for row in rep["rows"]:
            diff[row["n"]].append(row["mlp"] - max(row["logreg"], row["svm"]))
    top2 = sizes[-2:]
    ahead = all(all(x > 0 for x in diff[n]) for n in top2)
    return {"sizes": sizes, "mlp_minus_best_linear": {str(n): v for n, v in diff.items()},
            "mean": {str(n): float(np.mean([[row for row in rep["rows"] if row["n"] == n][0][k] for rep in reps]))
                     for n in sizes for k in ["logreg"]},
            "network_pulls_ahead": bool(ahead)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {"A": analysis_a(), "B": analysis_b(), "C": analysis_c(), "novelty": analysis_novelty(),
           "learning_curve": analysis_curve()}
    P.write_json(res, os.path.join(P.RESULTS, "analysis.json"))
    for k, v in res.items():
        print("%-15s %s" % (k, "missing" if v is None else "done"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
