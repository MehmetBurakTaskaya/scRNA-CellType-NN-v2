"""Experiment C: leave one study out on four human pancreas studies (W1, W3, W10).

    python scripts/07_experiment_c.py

The benchmark's combined, unaligned table (Baron, Muraro, Segerstolpe, Xin; alpha, beta, delta and gamma
cells). The first version's preprocessing on 2,000 genes, fitted on the three training studies.
Models: logistic regression (C = 1), linear SVM (C = 0.01), nearest centroid, kNN (k = 5), MLP (256,
dropout 0.2; epochs by early stopping on a random 10 % of training cells, refitted on all; 3 seeds).
Outputs results/predictions/c_<study>.csv and results/c.json.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    P.check_frozen()
    adata = P.load("pancreas")
    study = adata.obs["study"].astype(str).to_numpy()
    report = {}
    for s_test in P.STUDIES:
        out_csv = os.path.join(P.PRED_DIR, "c_%s.csv" % s_test.replace(" ", "_"))
        P.guard_once(out_csv)
        train, classes = P.keep_trainable(P.subset(adata, study != s_test))
        test = P.subset(adata, study == s_test)
        y = P.labels(train)
        pre = P.Preprocessor().fit(train)
        X, Xt = pre.transform(train), pre.transform(test)
        out = pd.DataFrame({"cell": test.obs_names, "true": P.labels(test)})
        fit_s = {}
        for name, param in (("logreg", P.LR_C_FIXED), ("svm", P.SVM_C), ("nearest_centroid", None), ("knn", P.KNN_K)):
            m = P.make_model(name, param)
            with P.Timer() as t:
                m.fit(X, y)
            out[name], fit_s[name] = m.predict(Xt), t.seconds
        fit_idx, val_idx = P.random_split(len(y), 0.1, seed=0)
        _, ep = P.train_mlp(X[fit_idx], y[fit_idx], classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"],
                            seed=0, X_val=X[val_idx], y_val=y[val_idx])
        for s in P.MLP_SEEDS:
            with P.Timer() as t:
                model, _ = P.train_mlp(X, y, classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=s, epochs=ep)
            out["mlp_seed%d" % s], _ = P.proba_predict(P.mlp_proba(model, Xt), classes)
            fit_s["mlp_seed%d" % s] = t.seconds
        os.makedirs(P.PRED_DIR, exist_ok=True)
        out.to_csv(out_csv, index=False, lineterminator="\n")
        metrics = {k: P.evaluate(out["true"], out[k], classes) for k in out.columns if k not in ("cell", "true")}
        seeds = [metrics["mlp_seed%d" % s]["median_f1"] for s in P.MLP_SEEDS]
        metrics["mlp"] = {"median_f1": float(np.mean(seeds)), "median_f1_sd": float(np.std(seeds, ddof=1)),
                          "classes": metrics["mlp_seed0"]["classes"]}
        report[s_test] = {"n_train": int(train.n_obs), "n_test": int(test.n_obs), "classes": classes,
                          "mlp_epochs": int(ep), "fit_seconds": fit_s, "metrics": metrics}
        print("%-12s LR %.3f  SVM %.3f  MLP %.3f" % (s_test, metrics["logreg"]["median_f1"],
                                                     metrics["svm"]["median_f1"], metrics["mlp"]["median_f1"]), flush=True)
    P.write_json(report, os.path.join(P.RESULTS, "c.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
