"""Experiment B: does Harmony close the cross-protocol gap of the first version? (W1, W4, W9)

    python scripts/06_experiment_b.py --arm pca --train 10Xv2      (one training protocol, six test sets)
    python scripts/06_experiment_b.py --arm harmony --train 10Xv2

PbmcBench, the first version's grid: train on donor 1 (pbmc1) of one protocol, test on donor 2 (pbmc2).
Both arms use the first version's preprocessing followed by a 50-component PCA fitted on the training cells.
The pca arm projects the test cells; the harmony arm corrects training and test embeddings together
(batch = training vs test cells; the test cells' labels are never used).
Models: logistic regression (C = 1), linear SVM (C = 0.01), nearest centroid, kNN (k = 5), MLP (256,
dropout 0.2; epochs by early stopping on a random 10 % of the training cells, then refitted on all of
them; 3 seeds).
Outputs results/predictions/b_<arm>_<train>__<test>.csv and results/b/<arm>_<train>.json.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def cells(adata, protocol, sample):
    m = (adata.obs["protocol"].astype(str) == protocol) & (adata.obs["sample"].astype(str) == sample)
    return P.subset(adata, m.values)


def fit_predict(Z, y, classes, Zt):
    out, fit_s = {}, {}
    for name, param in (("logreg", P.LR_C_FIXED), ("svm", P.SVM_C), ("nearest_centroid", None), ("knn", P.KNN_K)):
        m = P.make_model(name, param)
        with P.Timer() as t:
            m.fit(Z, y)
        out[name], fit_s[name] = m.predict(Zt), t.seconds
    fit_idx, val_idx = P.random_split(len(y), 0.1, seed=0)
    _, ep = P.train_mlp(Z[fit_idx], y[fit_idx], classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=0,
                        X_val=Z[val_idx], y_val=y[val_idx])
    for s in P.MLP_SEEDS:
        with P.Timer() as t:
            model, _ = P.train_mlp(Z, y, classes, P.MLP_DEFAULT["hidden"], P.MLP_DEFAULT["dropout"], seed=s, epochs=ep)
        out["mlp_seed%d" % s], _ = P.proba_predict(P.mlp_proba(model, Zt), classes)
        fit_s["mlp_seed%d" % s] = t.seconds
    return out, fit_s, int(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["pca", "harmony"], required=True)
    ap.add_argument("--train", choices=P.TRAIN_PROTOCOLS, required=True)
    a = ap.parse_args()
    P.check_frozen()
    adata = P.load("pbmcbench")
    train, classes = P.keep_trainable(cells(adata, a.train, "pbmc1"))
    y = P.labels(train)
    pre = P.Preprocessor().fit(train)
    X = pre.transform(train)
    pca = P.pca_fit(X)
    Z = pca.transform(X).astype(np.float32)
    report = {"arm": a.arm, "train": a.train, "classes": classes, "n_train": int(train.n_obs),
              "pca_explained_variance": float(pca.explained_variance_ratio_.sum()), "pairs": {}}
    for test_protocol in P.TEST_PROTOCOLS:
        out_csv = os.path.join(P.PRED_DIR, "b_%s_%s__%s.csv" % (a.arm, a.train, test_protocol))
        P.guard_once(out_csv)
        test = cells(adata, test_protocol, "pbmc2")
        Zt = pca.transform(pre.transform(test)).astype(np.float32)
        if a.arm == "harmony":
            with P.Timer() as th:
                Zc, Ztc = P.harmony(Z, Zt, seed=0)
            preds, fit_s, ep = fit_predict(Zc, y, classes, Ztc)
            harmony_s = th.seconds
        else:
            # refitted for each test set with the same seeds; 50 dimensions keep this cheap
            preds, fit_s, ep = fit_predict(Z, y, classes, Zt)
            harmony_s = None
        out = pd.DataFrame({"cell": test.obs_names, "true": P.labels(test)})
        for k, v in preds.items():
            out[k] = v
        os.makedirs(P.PRED_DIR, exist_ok=True)
        out.to_csv(out_csv, index=False, lineterminator="\n")
        metrics = {k: P.evaluate(out["true"], out[k], classes) for k in preds}
        seeds = [metrics["mlp_seed%d" % s]["median_f1"] for s in P.MLP_SEEDS]
        metrics["mlp"] = {"median_f1": float(np.mean(seeds)), "median_f1_sd": float(np.std(seeds, ddof=1)),
                          "classes": metrics["mlp_seed0"]["classes"]}
        report["pairs"][test_protocol] = {"n_test": int(test.n_obs), "mlp_epochs": ep, "fit_seconds": fit_s,
                                          "harmony_seconds": harmony_s, "metrics": metrics}
        print("%-8s %-9s -> %-10s LR %.3f  SVM %.3f  MLP %.3f" % (a.arm, a.train, test_protocol,
              metrics["logreg"]["median_f1"], metrics["svm"]["median_f1"], metrics["mlp"]["median_f1"]), flush=True)
    P.write_json(report, os.path.join(P.RESULTS, "b", "%s_%s.json" % (a.arm, a.train)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
