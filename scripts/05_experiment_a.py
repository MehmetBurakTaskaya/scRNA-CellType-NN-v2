"""Experiment A: leave one donor out on the Hao et al. 10x 3' data (W1, W3, W5).

    python scripts/05_experiment_a.py --donor P1      (one fold; run once per donor)

Per fold: the settings are chosen on an inner validation donor (the training donor after the test donor
in cyclic order) — logistic regression's C and the MLP's configuration and epoch count — then every model
is refitted on all seven training donors and the test donor is predicted once.
Outputs results/predictions/a_<donor>.csv and results/a/fold_<donor>.json.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def select(inner_tr, inner_va, classes):
    pre = P.Preprocessor().fit(inner_tr)
    Xi, Xv = pre.transform(inner_tr), pre.transform(inner_va)
    yi, yv = P.labels(inner_tr), P.labels(inner_va)
    lr_scores = []
    for c in P.C_GRID:
        m = P.make_model("logreg", c).fit(Xi, yi)
        lr_scores.append(P.evaluate(yv, m.predict(Xv), classes)["median_f1"])
    best_c = P.C_GRID[int(np.argmax(lr_scores))]
    mlp = []
    for cfg in P.MLP_GRID:
        model, ep = P.train_mlp(Xi, yi, classes, cfg["hidden"], cfg["dropout"], seed=0, X_val=Xv, y_val=yv)
        pred, _ = P.proba_predict(P.mlp_proba(model, Xv), classes)
        mlp.append({"config": cfg, "best_epoch": int(ep), "median_f1": P.evaluate(yv, pred, classes)["median_f1"]})
    i = int(np.argmax([r["median_f1"] for r in mlp]))
    return {"logreg_C_scores": dict(zip(map(str, P.C_GRID), lr_scores)), "logreg_C": best_c,
            "mlp_search": mlp, "mlp_config": mlp[i]["config"], "mlp_epochs": mlp[i]["best_epoch"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", choices=P.DONORS, required=True)
    d = ap.parse_args().donor
    P.check_frozen()
    out_csv = os.path.join(P.PRED_DIR, "a_%s.csv" % d)
    P.guard_once(out_csv)
    a = P.load_hao()
    donor = a.obs["donor"].astype(str).to_numpy()
    train, classes = P.keep_trainable(P.subset(a, donor != d))
    test = P.subset(a, donor == d)
    v = P.inner_donor(d)
    tr_donor = train.obs["donor"].astype(str).to_numpy()
    inner_tr = P.subset(train, tr_donor != v)
    inner_va = P.subset(train, tr_donor == v)
    inner_tr = P.subset(inner_tr, np.isin(P.labels(inner_tr), P.trainable_classes(P.labels(inner_tr))))
    with P.Timer() as t_sel:
        sel = select(inner_tr, inner_va, P.trainable_classes(P.labels(inner_tr)))
    print("fold %s: inner donor %s, LR C %s, MLP %s for %d epochs (%.0f s)" % (
        d, v, sel["logreg_C"], sel["mlp_config"], sel["mlp_epochs"], t_sel.seconds), flush=True)

    with P.Timer() as t_pre:
        pre = P.Preprocessor().fit(train)
        X, Xt = pre.transform(train), pre.transform(test)
    y = P.labels(train)
    out = pd.DataFrame({"cell": test.obs_names, "true": P.labels(test), "true_l1": P.labels(test, "label_l1")})
    fit_s, pred_s, metrics = {}, {}, {}
    for name, param in (("logreg", sel["logreg_C"]), ("svm", P.SVM_C), ("nearest_centroid", None), ("knn", P.KNN_K)):
        m = P.make_model(name, param)
        with P.Timer() as tf:
            m.fit(X, y)
        with P.Timer() as tp:
            out[name] = m.predict(Xt)
        fit_s[name], pred_s[name] = tf.seconds, tp.seconds
        print("  %-17s fit %6.1f s" % (name, tf.seconds), flush=True)
    for s in P.MLP_SEEDS:
        with P.Timer() as tf:
            model, _ = P.train_mlp(X, y, classes, sel["mlp_config"]["hidden"], sel["mlp_config"]["dropout"],
                                   seed=s, epochs=sel["mlp_epochs"])
        with P.Timer() as tp:
            proba = P.mlp_proba(model, Xt)
        out["mlp_seed%d" % s], out["mlp_seed%d_maxprob" % s] = P.proba_predict(proba, classes)
        fit_s["mlp_seed%d" % s], pred_s["mlp_seed%d" % s] = tf.seconds, tp.seconds
    os.makedirs(P.PRED_DIR, exist_ok=True)
    out.to_csv(out_csv, index=False, lineterminator="\n")

    for name in ("logreg", "svm", "nearest_centroid", "knn"):
        metrics[name] = P.evaluate(out["true"], out[name], classes)
    seeds = [P.evaluate(out["true"], out["mlp_seed%d" % s], classes) for s in P.MLP_SEEDS]
    for s, r in zip(P.MLP_SEEDS, seeds):
        metrics["mlp_seed%d" % s] = r
    metrics["mlp"] = {"median_f1": float(np.mean([r["median_f1"] for r in seeds])),
                      "median_f1_sd": float(np.std([r["median_f1"] for r in seeds], ddof=1)),
                      "macro_f1": float(np.mean([r["macro_f1"] for r in seeds])),
                      "accuracy": float(np.mean([r["accuracy"] for r in seeds])),
                      "f1": {c: float(np.mean([r["f1"][c] for r in seeds])) for c in seeds[0]["f1"]},
                      "classes": seeds[0]["classes"]}
    l2_to_l1 = train.obs.groupby("label", observed=True)["label_l1"].agg(lambda s: s.astype(str).mode()[0]).to_dict()
    P.write_json({"donor": d, "inner_donor": v, "n_train": int(train.n_obs), "n_test": int(test.n_obs),
                  "classes": classes, "selection": sel, "selection_seconds": t_sel.seconds,
                  "preprocess_seconds": t_pre.seconds, "fit_seconds": fit_s, "predict_seconds": pred_s,
                  "metrics": metrics, "l2_to_l1": {str(k): str(v) for k, v in l2_to_l1.items()}},
                 os.path.join(P.RESULTS, "a", "fold_%s.json" % d))
    print("fold %s: LR %.3f  SVM %.3f  MLP %.3f" % (d, metrics["logreg"]["median_f1"], metrics["svm"]["median_f1"],
                                                    metrics["mlp"]["median_f1"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
