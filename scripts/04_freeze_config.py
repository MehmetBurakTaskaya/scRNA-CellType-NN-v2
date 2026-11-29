"""Freeze every setting and the code that produces test numbers before anything is predicted (W15).

    python scripts/04_freeze_config.py

Writes results/frozen_config.json and its sha256 to results/frozen_config.sha256. Every experiment script
refuses to run if its code, or the shared pipeline, has changed since.
"""

import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402


def main():
    path = os.path.join(P.RESULTS, "frozen_config.json")
    if os.path.exists(path):
        raise SystemExit("%s exists; the configuration is already frozen" % path)
    cfg = {
        "frozen": datetime.datetime.now().isoformat(timespec="seconds"),
        "preprocessing": {"n_hvg": P.N_HVG, "hvg_flavor": "seurat", "target_sum": P.TARGET_SUM, "clip": P.CLIP,
                          "n_pcs": P.N_PCS, "min_cells": P.MIN_CELLS},
        "models": {"logreg_C_grid_A": P.C_GRID, "logreg_C_B_C": P.LR_C_FIXED, "svm_C": P.SVM_C, "knn_k": P.KNN_K,
                   "mlp_grid_A": P.MLP_GRID, "mlp_default_B_C": P.MLP_DEFAULT, "mlp_fixed": P.MLP_FIXED,
                   "mlp_seeds": P.MLP_SEEDS},
        "experiments": {
            "A": {"data": "hao, 5000 cells per donor, seed 0", "label": "celltype.l2", "folds": P.DONORS,
                  "inner_validation": "next donor in cyclic order"},
            "B": {"data": "pbmcbench", "train": P.TRAIN_PROTOCOLS, "test": P.TEST_PROTOCOLS, "arms": ["pca", "harmony"],
                  "harmony": "harmonypy 0.0.10, batch = train vs test, seed 0"},
            "C": {"data": "pancreas combined, unaligned", "folds": P.STUDIES},
            "novelty": {"train": ["P1", "P2", "P3", "P4", "P5", "P6"], "test": ["P7", "P8"],
                        "tasks": ["t_cells", "cd4_t", "cd4_tem"], "probability_threshold": P.PROB_THRESHOLD,
                        "distance": "mean distance to 10 nearest training cells in 50-PC space; 99th percentile of calibration"},
            "learning_curve": {"pool": ["P1", "P2", "P3", "P4", "P5", "P6"], "evaluate": "P7",
                               "sizes": [500, 1000, 2000, 5000, 10000, 20000, 30000], "repeats": [0, 1, 2]},
        },
        "code_sha256": P.code_hashes(),
    }
    P.write_json(cfg, path)
    digest = P.sha256_file(path)
    with open(os.path.join(P.RESULTS, "frozen_config.sha256"), "w", encoding="utf-8", newline="\n") as f:
        f.write("%s  frozen_config.json\n" % digest)
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
