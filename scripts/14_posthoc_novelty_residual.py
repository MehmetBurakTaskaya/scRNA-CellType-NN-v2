"""POST-HOC, exploratory: why did the distance detector miss every unseen cell? (written after the
novelty results were seen; not part of the frozen analysis plan)

    python scripts/14_posthoc_novelty_residual.py      -> results/posthoc_novelty_residual.json

For each task the preprocessing and the 50-component PCA are refitted exactly as in scripts/08_novelty.py
(same cells, same seed). For every test cell two numbers are compared between unseen and known cells:
  distance  the detector's score (mean distance to the 10 nearest training cells inside the PCA space)
  residual  the share of the cell's standardised expression that the PCA space cannot represent,
            ||x - reconstruction(x)||^2 / ||x||^2
The question is whether unseen cells differ mainly outside the space the detector looks in. Areas under
the ROC curve (unseen vs known) summarise each number, next to the same area for one minus the stored
maximum probabilities of logistic regression and of the MLP (mean over its seeds). No threshold is chosen
and no model is fitted.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

TASKS = {"t_cells": ("label_l1", ["CD4 T", "CD8 T", "other T"]), "cd4_t": ("label_l1", ["CD4 T"]),
         "cd4_tem": ("label", ["CD4 TEM"])}
TRAIN_DONORS = ["P1", "P2", "P3", "P4", "P5", "P6"]
TEST_DONORS = ["P7", "P8"]


def main():
    a = P.load_hao()
    donor = a.obs["donor"].astype(str).to_numpy()
    res = {"note": "post-hoc, exploratory; written after the novelty results were seen"}
    for task, (col, group) in TASKS.items():
        unseen_all = np.isin(a.obs[col].astype(str).to_numpy(), group)
        known_train, _ = P.keep_trainable(P.subset(a, np.isin(donor, TRAIN_DONORS) & ~unseen_all))
        test = P.subset(a, np.isin(donor, TEST_DONORS))
        is_unseen = np.isin(test.obs[col].astype(str).to_numpy(), group)
        fit_idx, _ = P.random_split(known_train.n_obs, 0.1, seed=0)
        fit = P.subset(known_train, fit_idx)
        pre = P.Preprocessor().fit(fit)
        X, Xt = pre.transform(fit), pre.transform(test)
        pca = P.pca_fit(X)
        R = pca.inverse_transform(pca.transform(Xt))
        resid = ((Xt - R) ** 2).sum(axis=1) / np.maximum((Xt ** 2).sum(axis=1), 1e-9)
        pred = pd.read_csv(os.path.join(P.PRED_DIR, "novelty_%s.csv" % task))
        if list(pred["cell"]) != list(test.obs_names):
            raise SystemExit("cell order differs from the stored predictions")
        dist = pred["distance_score"].to_numpy()
        mlp_auc = [roc_auc_score(is_unseen, 1 - pred["mlp_seed%d_maxprob" % s].to_numpy())
                   for s in P.MLP_SEEDS]
        res[task] = {"residual_median_unseen": float(np.median(resid[is_unseen])),
                     "residual_median_known": float(np.median(resid[~is_unseen])),
                     "auroc_residual": float(roc_auc_score(is_unseen, resid)),
                     "auroc_distance": float(roc_auc_score(is_unseen, dist)),
                     "auroc_logreg_uncertainty": float(roc_auc_score(is_unseen,
                                                                     1 - pred["logreg_maxprob"].to_numpy())),
                     "auroc_mlp_uncertainty_mean_of_seeds": float(np.mean(mlp_auc))}
        print("%-8s residual unseen %.2f vs known %.2f | AUROC residual %.2f, distance %.2f, "
              "1 - LR max prob %.2f, 1 - MLP max prob %.2f" % (
                  task, res[task]["residual_median_unseen"], res[task]["residual_median_known"],
                  res[task]["auroc_residual"], res[task]["auroc_distance"],
                  res[task]["auroc_logreg_uncertainty"], res[task]["auroc_mlp_uncertainty_mean_of_seeds"]),
              flush=True)
    P.write_json(res, os.path.join(P.RESULTS, "posthoc_novelty_residual.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
