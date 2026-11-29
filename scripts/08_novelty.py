"""Unseen cell types: a distance-based detector against the probability threshold (W11).

    python scripts/08_novelty.py --task t_cells | cd4_t | cd4_tem

Training donors P1-P6, test donors P7 and P8 of the Hao et al. 3' data. In each task one group of cell
types is left out of training. The known training cells are split 90 / 10 (seed 0): the 90 % fit the
preprocessing, the PCA and every model; the 10 % calibrate the detector's threshold and stop the MLP early.

  probability rule:  logistic regression (C = 1) or MLP (256, dropout 0.2; 3 seeds): Unknown if the top
                     class probability is below 0.7
  distance detector: in the training PCA space, mean distance to the 10 nearest training cells; Unknown
                     above the 99th percentile of the calibration cells; otherwise logistic regression's label

Outputs results/predictions/novelty_<task>.csv and results/novelty/<task>.json.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TASKS = {
    "t_cells": ("label_l1", ["CD4 T", "CD8 T", "other T"]),
    "cd4_t": ("label_l1", ["CD4 T"]),
    "cd4_tem": ("label", ["CD4 TEM"]),
}
TRAIN_DONORS = ["P1", "P2", "P3", "P4", "P5", "P6"]
TEST_DONORS = ["P7", "P8"]


def rates(pred, is_unseen):
    unk = np.asarray(pred, dtype=object) == P.UNKNOWN
    u, k = 100 * unk[is_unseen].mean(), 100 * unk[~is_unseen].mean()
    return {"unseen_called_unknown": float(u), "known_called_unknown": float(k), "separation": float(u - k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    task = ap.parse_args().task
    P.check_frozen()
    out_csv = os.path.join(P.PRED_DIR, "novelty_%s.csv" % task)
    P.guard_once(out_csv)
    col, group = TASKS[task]
    a = P.load_hao()
    donor = a.obs["donor"].astype(str).to_numpy()
    unseen_all = np.isin(a.obs[col].astype(str).to_numpy(), group)
    known_train = P.subset(a, np.isin(donor, TRAIN_DONORS) & ~unseen_all)
    known_train, classes = P.keep_trainable(known_train)
    test = P.subset(a, np.isin(donor, TEST_DONORS))
    is_unseen = np.isin(test.obs[col].astype(str).to_numpy(), group)
    fit_idx, cal_idx = P.random_split(known_train.n_obs, 0.1, seed=0)
    fit, cal = P.subset(known_train, fit_idx), P.subset(known_train, cal_idx)
    y = P.labels(fit)
    pre = P.Preprocessor().fit(fit)
    X, Xc, Xt = pre.transform(fit), pre.transform(cal), pre.transform(test)
    pca = P.pca_fit(X)
    Z, Zc, Zt = (pca.transform(M).astype(np.float32) for M in (X, Xc, Xt))

    out = pd.DataFrame({"cell": test.obs_names, "true": P.labels(test), "unseen": is_unseen})
    lr = P.make_model("logreg", P.LR_C_FIXED).fit(X, y)
    lr_proba = lr.predict_proba(Xt)
    out["logreg"], out["logreg_maxprob"] = P.proba_predict(lr_proba, lr.classes_, P.PROB_THRESHOLD)
    det = P.DistanceDetector().fit(Z, Zc)
    flagged = det.flag(Zt)
    lr_label, _ = P.proba_predict(lr_proba, lr.classes_)
    out["distance"] = np.where(flagged, P.UNKNOWN, lr_label)
    out["distance_score"] = det.score(Zt)
    _, ep = P.train_mlp(X, y, classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=0,
                        X_val=Xc, y_val=P.labels(cal))
    for s in P.MLP_SEEDS:
        model, _ = P.train_mlp(X, y, classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=s, epochs=ep)
        out["mlp_seed%d" % s], out["mlp_seed%d_maxprob" % s] = P.proba_predict(P.mlp_proba(model, Xt), classes,
                                                                               P.PROB_THRESHOLD)
    os.makedirs(P.PRED_DIR, exist_ok=True)
    out.to_csv(out_csv, index=False, lineterminator="\n")

    res = {"task": task, "left_out": group, "label_column": col, "n_fit": int(fit.n_obs), "n_cal": int(cal.n_obs),
           "n_test_unseen": int(is_unseen.sum()), "n_test_known": int((~is_unseen).sum()), "classes": classes,
           "distance_threshold": det.threshold, "mlp_epochs": int(ep), "methods": {}}
    for name in ["logreg", "distance"] + ["mlp_seed%d" % s for s in P.MLP_SEEDS]:
        r = rates(out[name], is_unseen)
        assigned = out.loc[is_unseen & (out[name] != P.UNKNOWN), name]
        r["unseen_assigned_to"] = {k: int(v) for k, v in assigned.value_counts().head(6).items()}
        r["known_median_f1"] = P.evaluate(out.loc[~is_unseen, "true"], out.loc[~is_unseen, name], classes)["median_f1"]
        res["methods"][name] = r
    mlp = [res["methods"]["mlp_seed%d" % s] for s in P.MLP_SEEDS]
    res["methods"]["mlp"] = {k: float(np.mean([m[k] for m in mlp]))
                             for k in ("unseen_called_unknown", "known_called_unknown", "separation", "known_median_f1")}
    P.write_json(res, os.path.join(P.RESULTS, "novelty", "%s.json" % task))
    for name in ("logreg", "mlp", "distance"):
        m = res["methods"][name]
        print("%-8s %-9s unseen->Unknown %5.1f%%  known->Unknown %5.1f%%  separation %+.1f" % (
            task, name, m["unseen_called_unknown"], m["known_called_unknown"], m["separation"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
