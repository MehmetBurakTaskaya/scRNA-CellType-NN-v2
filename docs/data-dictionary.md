# Data dictionary

Every count here was produced by opening the files: `scripts/01_download_data.py` (downloads, sizes and
sha256 in `results/download_manifest.json`), `scripts/02_build_anndata.py` (sparse conversion and counts →
`results/data_summary_*.json`), `scripts/03_summary_tables.py` (the tables → `results/data_tables.md`).

## Hao et al. 2021 (experiment A, the novelty experiment, the learning curve)

Hao Y, Hao S, Andersen-Nissen E, et al. Integrated analysis of multimodal single-cell data. *Cell*
2021;184:3573–3587, doi:[10.1016/j.cell.2021.04.048](https://doi.org/10.1016/j.cell.2021.04.048).
GEO [GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378).

- **What was fetched:** the per-sample GEO files of the 10x 3′ CITE-seq experiment, and the series' 3′
  cell metadata (1.23 GB in all):
  - RNA (GSM5008737): 33,538 genes × 161,764 cells, 354,321,830 non-zero values;
  - ADT (GSM5008738): 228 antibodies, including CD45RA and CD45RO.
- **Donors and samples:** eight donors (P1–P8), each sampled at three time points of a vaccine course.
- **Labels:** the authors clustered a joint RNA + protein neighbour graph (weighted nearest neighbours,
  WNN) and named the clusters at three levels.
  - The metadata hold 8 level-1, 31 level-2 and 58 level-3 categories. The paper reports 30 level-2 and
    57 level-3 categories; the extra one at each level is "Doublet".
  - Labels made with protein are less circular than RNA-only cluster labels, but they are still
    cluster-derived.
- **Used here:**
  - 5,000 cells drawn at random from each donor (seed 0), 40,000 cells in all. The full table would need
    about 2.8 GB as a sparse matrix.
  - Cells labelled "Doublet" (149) were removed before every experiment, as the benchmark of the first
    version did.
  - Level-2 labels are the primary labels.
- **Not used:** the 10x 5′ experiment of the same study (49,147 cells). Its level-2 labels were
  transferred from the 3′ reference by a classifier using the transcriptome only, so a 3′ → 5′ test would
  measure agreement with that transfer rather than with an independent label.

## PbmcBench (experiment B)

As in the first version: Ding et al. 2020 (*Nat Biotechnol* 38:737), from the filtered collection of
Abdelaal et al. 2019 on Zenodo ([10.5281/zenodo.3357167](https://doi.org/10.5281/zenodo.3357167),
CC-BY-4.0).
- 30,975 cells × 33,626 genes; two donors, seven protocols, thirteen samples.
- Labels come from clustering each library and naming each cluster by marker genes, so they are
  independent across libraries.

## Human pancreas (experiment C)

From the same Zenodo collection: `Inter-dataset/Pancreatic/Combined_HumanPancreas_data.csv`, the
benchmark's concatenation of four studies with genes intersected and without any alignment.
- 10,150 cells × 15,642 genes; alpha, beta, delta and gamma cells only.
- Studies: Baron et al. 2016, Muraro et al. 2016, Segerstolpe et al. 2016 and Xin et al. 2016. The study
  of each row comes from the row ranges in the benchmark's `Statistics.xlsx`.

## Counts

See `results/data_tables.md` for the full tables (level-2 counts per donor, pancreas classes per study).
