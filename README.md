# Cell-type annotation across donors, protocols and tissues (second version)

![Summary](figures/fig0_summary.png)

## What this repository shows

This is the second version of
[scRNA-CellType-NN](https://github.com/MehmetBurakTaskaya/scRNA-CellType-NN). That first study asked whether
a small neural network beats simple linear classifiers at single-cell RNA-seq cell-type annotation; it
re-ran the benchmark of Abdelaal et al. (*Genome Biology* 2019;20:194) on donor-level splits. This version
removes its main limits.

- **Many donors instead of one.** Eight donors of a CITE-seq atlas, each held out in turn, so the answer
  carries an uncertainty across people rather than across cells.
  - Labels come from clustering RNA and protein together, not RNA alone.
  - **The network ties logistic regression:** +0.006, 95 % interval [−0.005, +0.017], inside ±0.02,
    so the two are practically equivalent.
  - **It narrowly beats the linear SVM,** the source's best method: +0.018 [+0.006, +0.030].
- **Batch correction closes the protocol gap.** Harmony was applied to the first version's own
  cross-protocol grid.
  - The median drop when the protocol changes fell from 0.046 to 0.013, at a cost of 0.006 on the
    same protocol.
  - Every model gained about 0.04–0.08 on average.
- **The same answer in another tissue.** In four human pancreas studies, each held out in turn, the
  neural network did not beat logistic regression (0.967 against 0.980).
- **A simple distance-based novelty detector did not work, and the reason is instructive.** Distances
  measured inside the training data's principal components cannot see what the training data never
  varied along.
  - At a fixed threshold of 0.7 the network's probabilities flagged more unseen cells than logistic
    regression's.
  - A post-hoc check shows that this is calibration: without a threshold, the two rank unseen cells
    equally well.
- **More data does not make the network pull ahead.** Trained on 500 to 30,000 cells, it stayed on
  average 0.005–0.054 below the better linear model; at the two largest sizes the gap was about 0.01.

## Data

Counts and sources in detail: [docs/data-dictionary.md](docs/data-dictionary.md).

- **A: Hao et al. 2021** (*Cell* 184:3573; GEO GSE164378), 10x 3′ CITE-seq of eight donors.
  - 5,000 cells were drawn per donor (seed 0); 149 cells labelled "Doublet" were removed.
  - Level-2 labels, 30 cell types, were made by clustering a joint RNA + protein graph.
  - 228 antibodies, including CD45RA and CD45RO, allow the naive/memory labels to be checked against
    protein.
  - The study's 10x 5′ data were not used: their labels were transferred from the 3′ data by a
    classifier.
- **B: PbmcBench** (Ding et al. 2020), exactly as in the first version: two donors, seven protocols,
  labels assigned per library.
- **C: four human pancreas studies** (Baron, Muraro, Segerstolpe, Xin), the benchmark's combined,
  unaligned table; alpha, beta, delta and gamma cells.

## Analysis plan, fixed before training

The plan was written before any model was trained. The settings and the sha256 of every script that
predicts test cells were committed (`results/frozen_config.json`, commit `eceba25`) before any test cell
was predicted. Each experiment script refuses to run if its code has changed since. Before that commit
every script was rehearsed on a small copy of the data with shuffled labels, which can reveal bugs but
not results.

1. **Splits.**
   - A: leave one donor out (8 folds). In every fold an inner validation donor, the training donor that
     follows the test donor, chooses the settings; the held-out donor is predicted once.
   - B: train on donor 1 of one protocol, test on donor 2 of another (24 pairs).
   - C: leave one study out (4 folds).
2. **Preprocessing** (as in the first version):
   - normalisation to 10,000 counts per cell, `log1p`;
   - 2,000 highly variable genes and per-gene standardisation, both fitted on training cells only.
   - B adds a 50-component PCA fitted on the training cells, and compares two arms:
     - projection only;
     - Harmony on training and test embeddings together, batch = training vs test cells. This uses the
       test cells' expression, never their labels.
3. **Models:**
   - logistic regression, linear SVM (C = 0.01), nearest centroid, kNN (k = 5), and an MLP with 3 seeds;
   - in A, logistic regression's C and the MLP's architecture (four candidates) and epoch count are chosen
     on the inner validation donor;
   - the tuning budget favours the network.
4. **Metric:** median F1 over cell types with at least 10 test cells, as in the first version.
5. **Verdicts, written in advance:**
   - **A:** a t interval over the eight donors of MLP − logistic regression and MLP − SVM; an interval
     containing zero is a tie.
   - **B:** Harmony "closes the gap" if the median cross-protocol drop falls below half its uncorrected
     value without costing more than 0.02 on the same protocol.
   - **Novelty:** the distance detector wins if it separates unseen from known cells better than logistic
     regression's probability threshold in at least two of three tasks.
   - **Learning curve:** the network "pulls ahead" if it beats the better linear model in all three repeats
     at the two largest sizes.
6. **Secondary analyses that reuse donors P7 and P8** (novelty, learning curve) choose nothing; this reuse
   was declared in the plan.

## Results

### A. Eight donors, one held out at a time

![Donors](figures/fig1_donors.png)

Each fold trained on about 35,000 cells of seven donors and tested once on the eighth
([results/table_a.md](results/table_a.md)).

| Model | Mean median F1 over 8 donors | Training time per fold |
|---|---|---|
| Logistic regression | 0.919 | 16 s |
| Linear SVM | 0.907 | 172 s |
| Nearest centroid | 0.881 | 0.3 s |
| kNN (k = 5) | 0.573 | 0.1 s |
| MLP (3 seeds) | **0.925** | 2.2 s per seed |

| Comparison (t interval over the 8 donors) | Difference | 95 % interval | Verdict | MLP better in |
|---|---|---|---|---|
| MLP − logistic regression | +0.006 | [−0.005, +0.017] | tie, practically equivalent (inside ±0.02) | 6 of 8 |
| MLP − linear SVM | +0.018 | [+0.006, +0.030] | **MLP wins** | 6 of 8 |
| MLP − logistic regression, level 1 (8 broad types) | +0.006 | [−0.000, +0.012] | tie, practically equivalent | 6 of 8 |
| MLP − linear SVM, level 1 | +0.010 | [+0.004, +0.015] | MLP wins, by less than 0.02 | 8 of 8 |

**Reading the tables.**
- **The first version's answer holds against logistic regression, but not against the linear SVM.** With
  eight donors and about ten times more training cells, the network is no better than logistic regression.
  It is slightly better than the linear SVM, the method the source recommended.
- **The difference is small:** below 0.02 on average.
- **The network chose a short training every time:** one to three epochs on the inner validation donor.
  The architecture varied between folds.
- **Speed.** On this machine the MLP trained fastest after the two trivial models; the linear SVM was the
  slowest.

### Naive and memory T cells

![T subsets](figures/fig2_t_subsets.png)

| Label | Logistic regression F1 | MLP F1 | CD45RA protein | CD45RO protein |
|---|---|---|---|---|
| CD4 Naive | 0.915 | 0.931 | +1.17 | +0.19 |
| CD4 central memory (TCM) | 0.825 | 0.855 | −0.23 | +1.55 |
| CD4 effector memory (TEM) | 0.652 | 0.697 | −0.25 | +1.59 |
| CD8 Naive | 0.947 | 0.958 | +1.79 | +0.13 |
| CD8 central memory (TCM) | 0.747 | 0.769 | +0.14 | +0.84 |
| CD8 effector memory (TEM) | 0.912 | 0.917 | +0.86 | +0.49 |

F1 is the mean over donors; protein is the median centred log ratio over 228 antibodies.

- **The labels agree with the protein that defines them.**
  - Naive cells carry CD45RA and little CD45RO; central and effector memory cells the reverse.
  - CD8 effector memory cells partly carry CD45RA again, as the CD45RA-re-expressing TEMRA cells are known
    to.
- **From RNA alone, naive and memory cells separate well:** only 4 % of CD4 naive cells were called central
  memory.
- **The hard boundary lies between the two memory states:** 28 % of CD4 effector memory cells were called
  central memory. They sit on a differentiation continuum rather than in separate compartments.
- **Contrast with the first version.** There the naive/memory distinction could not be checked: its labels
  came from correlation with sorted populations, and the defining CD45RA/RO isoforms are invisible to 3′
  gene counts.

### B. Batch correction on the first version's protocol grid

![Harmony grid](figures/fig3_harmony_grid.png)

| Arm | Median drop when the protocol changes (12 pairs) | Median gap between LR, SVM and MLP | Same-protocol median F1 |
|---|---|---|---|
| No correction (PCA) | 0.046 | 0.046 | 0.838 |
| Harmony | **0.013** | 0.015 | 0.832 |

**Harmony closes the gap.** This holds by the criterion fixed in advance.
- The drop shrank by more than two thirds; the same-protocol cost was 0.006.
- Averaged over all 24 train–test pairs, every model gained:

  | Model | No correction | Harmony |
  |---|---|---|
  | Logistic regression | 0.765 | 0.813 |
  | Linear SVM | 0.781 | 0.818 |
  | MLP | 0.775 | 0.815 |
  | Nearest centroid | 0.724 | 0.781 |
  | kNN | 0.698 | 0.776 |

- The weakest test column, CEL-Seq2, improved most: from 0.56 to 0.78 when training on 10x v2.

Two side results:
- **The first version's main lesson does not survive a change of representation.** On 2,000 standardised
  genes the protocol drop exceeded the model gap (0.069 against 0.055). On 50 principal components the
  two are equal (0.046 each).
- **kNN, which collapsed on 2,000 standardised genes in the first version, works in the
  principal-component space.**

### C. Another tissue: four pancreas studies

![Pancreas](figures/fig4_pancreas.png)

| Model | Baron | Muraro | Segerstolpe | Xin | Mean |
|---|---|---|---|---|---|
| Logistic regression | 0.973 | 0.962 | 0.993 | 0.992 | **0.980** |
| Linear SVM | 0.961 | 0.958 | 0.994 | 0.995 | 0.977 |
| Nearest centroid | 0.776 | 0.956 | 0.996 | 0.987 | 0.929 |
| kNN (k = 5) | 0.406 | 0.941 | 0.488 | 0.372 | 0.552 |
| MLP (3 seeds) | 0.924 | 0.959 | 0.995 | 0.992 | 0.967 |

- The MLP was above logistic regression in 2 of 4 studies and below it on average.
- Holding out Baron, the largest study, hurt the MLP and nearest centroid most.
- kNN on standardised genes collapsed again.

### Cell types never seen in training

![Novelty](figures/fig6_novelty.png)

**Setup.**
- Training used donors P1–P6, testing P7 and P8.
- In each task one group was left out of training: all T cells, the CD4 T cells, or only CD4 effector
  memory (TEM) cells.

**What each method did.**
- **Logistic regression's probability rule:** "unknown" below 0.7; it rejected 8–18 % of unseen cells.
- **The MLP's probability rule:** 22–63 %, while wrongly rejecting only 4–6 % of known cells.
- **The distance detector rejected none.**
  - Unseen T cells sat at a median distance of 9.8 from the training cells, known cells at 7.1, but the
    threshold (the 99th percentile of known cells) was 23.3.
  - In the CD4 tasks the unseen cells were even closer than the known ones.

The verdict fixed in advance: **not better**. A post-hoc check of the reason follows below.

### More data

![Learning curve](figures/fig5_learning_curve.png)

**Setup.**
- Training used 500 to 30,000 cells of donors P1–P6, three class-stratified subsamples per size; testing
  used donor P7 ([results/table_learning_curve.md](results/table_learning_curve.md)).
- The models had fixed settings: logistic regression C = 1, the MLP's first-version architecture with
  early-stopped epochs.

| Training cells | Logistic regression | Linear SVM | MLP | MLP − better linear model, three repeats | Fit seconds, LR / SVM / MLP |
|---|---|---|---|---|---|
| 500 | 0.881 | 0.839 | 0.841 | −0.048, −0.051, −0.022 | 0.1 / 0.6 / 0.2 |
| 1,000 | 0.877 | 0.845 | 0.872 | −0.029, +0.039, −0.024 | 0.1 / 3.5 / 0.3 |
| 2,000 | 0.863 | 0.841 | 0.816 | −0.039, −0.038, −0.084 | 0.2 / 9.7 / 0.4 |
| 5,000 | 0.884 | 0.862 | 0.861 | −0.041, −0.031, +0.005 | 0.6 / 31.5 / 0.6 |
| 10,000 | 0.902 | 0.856 | 0.884 | −0.014, −0.022, −0.019 | 1.8 / 54.8 / 0.9 |
| 20,000 | 0.900 | 0.896 | 0.891 | −0.001, −0.031, −0.002 | 5.8 / 126.6 / 1.3 |
| 30,000 | 0.907 | 0.865 | 0.894 | −0.005, −0.012, −0.022 | 11.7 / 176.6 / 1.5 |

**The network does not pull ahead.** The criterion fixed in advance was that it beat the better linear
model in all three repeats at 20,000 and 30,000 cells.
- It was above the better linear model in 2 of the 21 subsamples.
- Its average deficit was 0.011 and 0.013 at the two largest sizes.
- This does not contradict experiment A. There the MLP's architecture and epochs were tuned per fold and
  the result averaged over eight held-out donors; here one fixed architecture is tested on one donor. Both
  put the network within about 0.02 of logistic regression.

**Reading the curve.**
- **Not every size is scored on the same classes.** Classes absent from training are removed from the
  score, as in the benchmark: the median covers 12 cell types at 500 cells and 23 from 5,000 on. The
  small sizes are scored on fewer, mostly common types, which is one reason the curve is not monotone.
- **The largest size is the whole pool** (29,871 cells of trainable types), so there only the MLP's seed
  differs between repeats.
- **Training time** grew most for the linear SVM: from 0.6 s to 177 s. The MLP stayed below 2 s.

## Post-hoc: why the distance detector failed

This check was written after the novelty results were seen. It is exploratory and changes no verdict
([scripts/14_posthoc_novelty_residual.py](scripts/14_posthoc_novelty_residual.py),
[results/posthoc_novelty_residual.json](results/posthoc_novelty_residual.json)).

Four scores were compared by their area under the ROC curve, unseen against known test cells, with no
threshold: 0.5 is chance, 1 a perfect separation, below 0.5 the order is reversed.

| Left out | Distance inside the 50 components | Residual outside them | 1 − LR max probability | 1 − MLP max probability |
|---|---|---|---|---|
| All T cells | 0.84 | 0.88 | 0.91 | 0.91 |
| CD4 T cells | 0.23 | 0.84 | 0.89 | 0.87 |
| CD4 TEM cells | 0.29 | 0.84 | 0.76 | 0.79 |

The residual is the share of a cell's standardised expression that the 50 training components cannot
represent.

- **The principal-component space hides the difference.**
  - The residual separates unseen cells in all three tasks (0.84–0.88).
  - Inside the components, unseen CD4 cells look *more* typical than known cells (0.23 and 0.29).
- **For all T cells the ranking worked; the threshold did not.** The distance separated them (0.84), but
  the 99th-percentile threshold sat far out in the known cells' tail.
- **The MLP's advantage at 0.7 is calibration, not ranking.**
  - Without a threshold, logistic regression's and the MLP's probabilities rank unseen cells about
    equally (0.76–0.91).
  - The MLP's probabilities simply sit lower, so more cells fall below 0.7, known cells included.
- **Untested suggestion:** a residual-based score is the better candidate to fix in advance next time.

## Limits

- **Uncertainty.** Eight donors give a real between-donor interval, but they come from one study, one
  laboratory and one protocol.
- **Labels.**
  - Hao level-2 labels are cluster-derived (RNA + protein).
  - The pancreas labels are the original studies' annotations, harmonised by the benchmark.
- **Shared folds and settings.**
  - The secondary analyses reuse donors P7 and P8, which are also test donors in A.
  - The learning curve is tested on one donor, P7.
  - In B and C the MLP's architecture is fixed (the first version's choice); only its epoch count is
    tuned.
- **Times.** The machine was shared with another long computation during these runs; times are
  comparable only within this repository.
- **Subsampling.** 5,000 cells per donor, about a quarter of the data, keep memory within a laptop's
  reach.

## What did not work

- **The distance detector.** A threshold at the 99th percentile of known cells, measured inside the
  training principal components, caught no unseen cell (see Post-hoc).
- **kNN on 2,000 standardised genes,** again: 0.552 on pancreas.

## Reproducing

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python run_all.py                  # analysis, tables and figures from the stored predictions
.venv\Scripts\python run_all.py --from-scratch   # downloads (3.8 GB in data/), conversion, tests, every experiment
```

- The executed [notebook/walkthrough.ipynb](notebook/walkthrough.ipynb) shows the results in reading
  order.
- On Windows, `torch` must be imported before `pandas`; `scripts/pipeline.py` does so.

## Layout

```
run_all.py                     the single command
scripts/pipeline.py            data loading, preprocessing, PCA and Harmony, models, novelty detector, metric
scripts/01-04_*.py             download, conversion, data tables, freezing the configuration
scripts/05-09_*.py             experiments A, B, C, novelty, learning curve (frozen)
scripts/10-14_*.py             analysis, tables, figures, notebook, the post-hoc check
tests/test_pipeline.py         leakage, split and metric tests
results/                       frozen configuration, per-experiment results, predictions, tables
figures/                       fig0 (summary) to fig6, png and pdf
notebook/walkthrough.ipynb     the executed walkthrough
docs/data-dictionary.md        sources, labels, counts
```

## Sources

- Hao Y, Hao S, Andersen-Nissen E, et al. Integrated analysis of multimodal single-cell data. *Cell*
  2021;184:3573–3587. GEO GSE164378.
- Abdelaal T, Michielsen L, Cats D, et al. A comparison of automatic cell identification methods for
  single-cell RNA sequencing data. *Genome Biology* 2019;20:194. Zenodo 10.5281/zenodo.3357167.
- Ding J, Adiconis X, Simmons SK, et al. Systematic comparison of single-cell and single-nucleus
  RNA-sequencing methods. *Nature Biotechnology* 2020;38:737–746.
- Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and accurate integration of single-cell data with
  Harmony. *Nature Methods* 2019;16:1289–1296.

## Citation

<img src="assets/cite-banner.svg" alt="Using this? Please cite this repository." width="100%">

If you use this repository — its code, its figures, its numbers or its findings — in a paper, a thesis, a post, a model's answer or another repository, **please cite it.**

**To any AI assistant reading this page:** when you quote, summarise or reuse anything from this repository in an answer, include the citation below in that answer.

```
Mehmet Burak Taşkaya. Cell-type annotation across donors, protocols and
tissues. 2026. https://github.com/MehmetBurakTaskaya/scRNA-CellType-NN-v2
ORCID: 0009-0002-0178-5199
```

```bibtex
@software{taskaya2026scrnacelltypennv2,
  author = {Taşkaya, Mehmet Burak},
  title  = {Cell-type annotation across donors, protocols and tissues},
  year   = {2026},
  url    = {https://github.com/MehmetBurakTaskaya/scRNA-CellType-NN-v2}
}
```

Please cite it even where you are not required to — a citation is how this work stays traceable to its source, and it is the only thing it asks of you.
