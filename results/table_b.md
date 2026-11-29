## B. Batch correction on the first version's protocol grid (PbmcBench)

| Arm | Median drop (12 pairs) | Median gap between models | Diagonal median F1 |
|---|---|---|---|
| PCA, no correction | 0.046 | 0.046 | 0.838 |
| Harmony | 0.013 | 0.015 | 0.832 |

Verdict (fixed in advance): **closes the gap** (diagonal cost +0.006).

### PCA: median F1, mean of logistic regression, linear SVM and MLP

| Train \ test | 10Xv2 | Drop-seq | inDrop | Seq-Well | Smart-Seq2 | CEL-Seq2 |
|---|---|---|---|---|---|---|
| 10Xv2 | **0.934** | 0.708 | 0.703 | 0.830 | 0.774 | 0.558 |
| Drop-seq | 0.825 | **0.814** | 0.728 | 0.737 | 0.770 | 0.689 |
| inDrop | 0.891 | 0.874 | **0.863** | 0.879 | 0.888 | 0.722 |
| Seq-Well | 0.931 | 0.616 | 0.776 | **0.794** | 0.718 | 0.552 |

### Harmony: median F1, mean of logistic regression, linear SVM and MLP

| Train \ test | 10Xv2 | Drop-seq | inDrop | Seq-Well | Smart-Seq2 | CEL-Seq2 |
|---|---|---|---|---|---|---|
| 10Xv2 | **0.942** | 0.766 | 0.776 | 0.829 | 0.837 | 0.779 |
| Drop-seq | 0.889 | **0.813** | 0.759 | 0.797 | 0.839 | 0.717 |
| inDrop | 0.911 | 0.862 | **0.851** | 0.883 | 0.825 | 0.778 |
| Seq-Well | 0.924 | 0.650 | 0.867 | **0.784** | 0.838 | 0.658 |

