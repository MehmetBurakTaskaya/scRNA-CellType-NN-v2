## Learning curve (train on donors P1-P6, evaluate on P7)

| Training cells | Classes trained / in the median | Logistic regression | Linear SVM | MLP | MLP − best linear (per repeat) | Fit seconds, LR / SVM / MLP |
|---|---|---|---|---|---|---|
| 500 | 12 / 12 | 0.881 | 0.839 | 0.841 | -0.048, -0.051, -0.022 | 0.1 / 0.6 / 0.2 |
| 1,000 | 17 / 17 | 0.877 | 0.845 | 0.872 | -0.029, +0.039, -0.024 | 0.1 / 3.5 / 0.3 |
| 2,000 | 19 / 19 | 0.863 | 0.841 | 0.816 | -0.039, -0.038, -0.084 | 0.2 / 9.7 / 0.4 |
| 5,000 | 24 / 23 | 0.884 | 0.862 | 0.861 | -0.041, -0.031, +0.005 | 0.6 / 31.5 / 0.6 |
| 10,000 | 25 / 23 | 0.902 | 0.856 | 0.884 | -0.014, -0.022, -0.019 | 1.8 / 54.8 / 0.9 |
| 20,000 | 29 / 23 | 0.900 | 0.896 | 0.891 | -0.001, -0.031, -0.002 | 5.8 / 126.6 / 1.3 |
| 30,000 | 30 / 23 | 0.907 | 0.865 | 0.894 | -0.005, -0.012, -0.022 | 11.7 / 176.6 / 1.5 |

Verdict (fixed in advance): the network **does not pull ahead** (it would need to beat the better linear model in all three repeats at the two largest sizes).

Means over three repeats (seed = repeat). The largest size is the whole pool (29,871 cells of trainable types) in every repeat; there only the MLP's seed differs.
