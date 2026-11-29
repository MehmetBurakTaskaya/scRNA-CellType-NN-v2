"""Learning curve with much more data than the first version (W12).

    python scripts/09_learning_curve.py --repeat 0 | 1 | 2

Training pool: donors P1-P6 of the Hao et al. 3' data (30,000 cells); class-stratified subsamples of
500, 1,000, 2,000, 5,000, 10,000, 20,000 and 30,000 cells; evaluation on donor P7.
Logistic regression (C = 1), linear SVM (C = 0.01), MLP (256, dropout 0.2; epochs by early stopping on
10 % of the subsample, then refitted on all of it; seed = repeat). The preprocessing is refitted on every
subsample. Outputs results/learning_curve/repeat_<r>.json.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SIZES = [500, 1000, 2000, 5000, 10000, 20000, 30000]
POOL = ["P1", "P2", "P3", "P4", "P5", "P6"]
EVAL = "P7"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, choices=[0, 1, 2], required=True)
    r = ap.parse_args().repeat
    P.check_frozen()
    a = P.load_hao()
    donor = a.obs["donor"].astype(str).to_numpy()
    pool = P.subset(a, np.isin(donor, POOL))
    ev = P.subset(a, donor == EVAL)
    yev = P.labels(ev)
    lab = P.labels(pool)
    rows = []
    for n in SIZES:
        if n >= pool.n_obs:
            sub = pool
        else:
            strat = np.where(np.isin(lab, P.trainable_classes(lab)), lab, "rare")
            idx, _ = train_test_split(np.arange(pool.n_obs), train_size=n, stratify=strat, random_state=r)
            sub = P.subset(pool, np.sort(idx))
        sub, classes = P.keep_trainable(sub)
        y = P.labels(sub)
        pre = P.Preprocessor().fit(sub)
        X, Xe = pre.transform(sub), pre.transform(ev)
        row = {"n": n, "n_trained_cells": int(sub.n_obs), "n_classes": len(classes)}
        for name, param in (("logreg", P.LR_C_FIXED), ("svm", P.SVM_C)):
            m = P.make_model(name, param)
            with P.Timer() as t:
                m.fit(X, y)
            row[name] = P.evaluate(yev, m.predict(Xe), classes)["median_f1"]
            row[name + "_fit_seconds"] = t.seconds
        fit_idx, val_idx = P.random_split(len(y), 0.1, seed=r)
        _, ep = P.train_mlp(X[fit_idx], y[fit_idx], classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"],
                            seed=r, X_val=X[val_idx], y_val=y[val_idx])
        with P.Timer() as t:
            model, _ = P.train_mlp(X, y, classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=r, epochs=ep)
        row["mlp"] = P.evaluate(yev, P.proba_predict(P.mlp_proba(model, Xe), classes)[0], classes)["median_f1"]
        row["mlp_fit_seconds"], row["mlp_epochs"] = t.seconds, int(ep)
        row["n_eval_classes"] = len(P.evaluate(yev, yev, classes)["classes"])
        rows.append(row)
        print("repeat %d  n %6d  classes %2d  LR %.3f  SVM %.3f  MLP %.3f (%d epochs)" % (
            r, n, len(classes), row["logreg"], row["svm"], row["mlp"], ep), flush=True)
    P.write_json({"repeat": r, "pool": POOL, "evaluated_on": EVAL, "rows": rows},
                 os.path.join(P.RESULTS, "learning_curve", "repeat_%d.json" % r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
