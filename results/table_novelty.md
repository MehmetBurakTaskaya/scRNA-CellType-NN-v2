## Unseen cell types (donors P1-P6 trained, P7 and P8 tested)

| Left out | Method | Unseen called Unknown (%) | Known called Unknown (%) | Separation | Known median F1 |
|---|---|---|---|---|---|
| CD4 T, CD8 T, other T | LR, probability < 0.7 | 13.7 | 1.3 | +12.4 | 0.961 |
| CD4 T, CD8 T, other T | MLP, probability < 0.7 | 63.4 | 3.8 | +59.6 | 0.978 |
| CD4 T, CD8 T, other T | Distance detector + LR | 0.0 | 1.1 | -1.1 | 0.940 |
| CD4 T | LR, probability < 0.7 | 17.5 | 2.0 | +15.6 | 0.944 |
| CD4 T | MLP, probability < 0.7 | 27.0 | 5.0 | +22.0 | 0.962 |
| CD4 T | Distance detector + LR | 0.0 | 1.1 | -1.1 | 0.927 |
| CD4 TEM | LR, probability < 0.7 | 8.4 | 2.6 | +5.8 | 0.922 |
| CD4 TEM | MLP, probability < 0.7 | 21.8 | 5.9 | +15.9 | 0.958 |
| CD4 TEM | Distance detector + LR | 0.0 | 1.6 | -1.6 | 0.903 |

Verdict (fixed in advance): **not better** (distance beats the probability rule in 0 of 3 tasks).
