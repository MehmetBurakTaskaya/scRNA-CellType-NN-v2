## Naive and memory T cells (A)

Mean F1 over the donors where the class had at least 10 test cells, and the CD45RA / CD45RO protein of each label (median centred log ratio over the 228 antibodies).

| Label | Logistic regression F1 | MLP F1 | CD45RA protein | CD45RO protein | Cells |
|---|---|---|---|---|---|
| CD4 Naive | 0.915 | 0.931 | +1.17 | +0.19 | 4445 |
| CD4 TCM | 0.825 | 0.855 | -0.23 | +1.55 | 3850 |
| CD4 TEM | 0.652 | 0.697 | -0.25 | +1.59 | 1091 |
| CD8 Naive | 0.947 | 0.958 | +1.79 | +0.13 | 2750 |
| CD8 TCM | 0.747 | 0.769 | +0.14 | +0.84 | 766 |
| CD8 TEM | 0.912 | 0.917 | +0.86 | +0.49 | 2761 |

Where each T subset goes, logistic regression (row fractions, all folds):

| Label \ predicted | CD4 Naive | CD4 TCM | CD4 TEM | CD8 Naive | CD8 TCM | CD8 TEM | other |
|---|---|---|---|---|---|---|---|
| CD4 Naive | 0.94 | 0.04 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 |
| CD4 TCM | 0.07 | 0.85 | 0.06 | 0.00 | 0.01 | 0.00 | 0.02 |
| CD4 TEM | 0.01 | 0.28 | 0.66 | 0.00 | 0.01 | 0.01 | 0.03 |
| CD8 Naive | 0.03 | 0.00 | 0.00 | 0.95 | 0.01 | 0.01 | 0.00 |
| CD8 TCM | 0.04 | 0.09 | 0.02 | 0.10 | 0.69 | 0.06 | 0.01 |
| CD8 TEM | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.93 | 0.04 |
