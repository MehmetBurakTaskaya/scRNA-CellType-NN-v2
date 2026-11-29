## A. Leave one donor out (Hao et al. 10x 3', level-2 labels)

Median F1 on each held-out donor; each column is one fold.

| Model | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.909 | 0.909 | 0.931 | 0.898 | 0.923 | 0.933 | 0.914 | 0.931 | **0.919** |
| Linear SVM | 0.904 | 0.909 | 0.910 | 0.873 | 0.910 | 0.929 | 0.896 | 0.923 | **0.907** |
| Nearest centroid | 0.852 | 0.815 | 0.876 | 0.848 | 0.918 | 0.931 | 0.903 | 0.908 | **0.881** |
| kNN (k = 5) | 0.571 | 0.667 | 0.578 | 0.544 | 0.560 | 0.552 | 0.544 | 0.571 | **0.573** |
| MLP (3 seeds) | 0.918 | 0.908 | 0.906 | 0.911 | 0.935 | 0.947 | 0.929 | 0.944 | **0.925** |
| Classes in the median | 23 | 23 | 20 | 18 | 22 | 20 | 23 | 20 | |
| LR C chosen | 0.1 | 0.01 | 0.01 | 0.01 | 0.1 | 1.0 | 0.1 | 1.0 | |
| MLP chosen | 256 / 0.2, 3 ep | 256 / 0.5, 2 ep | 512x128 / 0.2, 1 ep | 256 / 0.5, 3 ep | 256 / 0.5, 3 ep | 512x128 / 0.5, 2 ep | 256 / 0.2, 2 ep | 256 / 0.2, 2 ep | |

Differences over the eight donors (t interval, 95 %):

| Comparison | Mean | 95 % interval | Verdict | Inside ±0.02 | MLP better |
|---|---|---|---|---|---|
| MLP − logistic regression (level 2) | +0.006 | [-0.005, +0.017] | tie | yes | 6 of 8 |
| MLP − linear SVM (level 2) | +0.018 | [+0.006, +0.030] | mlp wins | no | 6 of 8 |
| MLP − logistic regression (level 1) | +0.006 | [-0.000, +0.012] | tie | yes | 6 of 8 |
| MLP − linear SVM (level 1) | +0.010 | [+0.004, +0.015] | mlp wins | yes | 8 of 8 |

Median training time per fold (s): Logistic regression 16.1, Linear SVM 172.2, Nearest centroid 0.3, kNN (k = 5) 0.1, MLP 2.2 (per seed). Measured on a shared machine.
