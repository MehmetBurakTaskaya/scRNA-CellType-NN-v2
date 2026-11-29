"""Convert the downloads into sparse AnnData files and count what is in them.

    python scripts/02_build_anndata.py --group hao | pbmcbench | pancreas

hao        5,000 randomly chosen cells per donor (seed 0) of the 10x 3' data: RNA counts as a sparse
           matrix, the 228 antibody (ADT) counts in .obsm["adt"], cell metadata in .obs. The 1.1 GB
           compressed matrix is streamed in chunks; only the chosen cells' entries are kept.
pbmcbench  as in the first version (all 13 samples, unfiltered genes).
pancreas   the benchmark's combined, unaligned human pancreas table; the study of each row comes from the
           row ranges in its Statistics.xlsx.

Outputs data/processed/<group>.h5ad and results/data_summary_<group>.json. Nothing is selected or scaled
by expression here.
"""

import argparse
import gzip
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
CELLS_PER_DONOR = 5000
SEED = 0


def read_mtx_selected(path, keep_col, n_keep, chunk=8_000_000):
    """Stream a gzipped MatrixMarket file (genes x cells); return cells x genes CSR for kept cells.
    keep_col maps a 0-based cell (column) index to its new row index, or -1."""
    with gzip.open(path, "rt") as f:
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        n_genes, n_cells, nnz = (int(x) for x in line.split())
        # The matrix stores cells one after another and the kept cells' new indices follow file order,
        # so the kept entries arrive already in CSR order: append data and gene indices, count per row.
        cols, vals = [], []
        per_row = np.zeros(n_keep, dtype=np.int64)
        t0, seen, last_row, last_gene = time.time(), 0, -1, -1
        for df in pd.read_csv(f, sep=" ", header=None, names=["g", "c", "v"], chunksize=chunk,
                              dtype={"g": np.int32, "c": np.int32, "v": np.float32}, engine="c"):
            r = keep_col[df["c"].to_numpy() - 1]
            m = r >= 0
            r, g = r[m], df["g"].to_numpy()[m] - 1
            if len(r):
                if r[0] < last_row or np.any(np.diff(r) < 0):
                    raise ValueError("cells are not stored in order; this reader assumes they are")
                same = np.concatenate([[r[0] == last_row], r[1:] == r[:-1]])
                prev_g = np.concatenate([[last_gene], g[:-1]])
                if np.any(same & (g <= prev_g)):
                    raise ValueError("genes are not sorted within a cell")
                last_row, last_gene = int(r[-1]), int(g[-1])
                per_row += np.bincount(r, minlength=n_keep)
                cols.append(g.astype(np.int32))
                vals.append(df["v"].to_numpy()[m])
            seen += len(df)
            print("  %s: %.0f / %.0f M entries, %.0f s" % (os.path.basename(path), seen / 1e6, nnz / 1e6,
                                                         time.time() - t0), flush=True)
    if seen != nnz:
        raise ValueError("read %d entries, header says %d" % (seen, nnz))
    indptr = np.concatenate([[0], np.cumsum(per_row)])
    X = sp.csr_matrix((np.concatenate(vals), np.concatenate(cols), indptr), shape=(n_keep, n_genes))
    return X, n_cells


def build_hao():
    d = os.path.join(RAW, "hao")
    meta = pd.read_csv(os.path.join(d, "GSE164378_sc.meta.data_3P.csv.gz"), index_col=0)
    rna_bc = pd.read_csv(os.path.join(d, "GSM5008737_RNA_3P-barcodes.tsv.gz"), header=None)[0].astype(str)
    adt_bc = pd.read_csv(os.path.join(d, "GSM5008738_ADT_3P-barcodes.tsv.gz"), header=None)[0].astype(str)
    genes = pd.read_csv(os.path.join(d, "GSM5008737_RNA_3P-features.tsv.gz"), header=None, sep="\t")
    adt_names = pd.read_csv(os.path.join(d, "GSM5008738_ADT_3P-features.tsv.gz"), header=None, sep="\t")[0].astype(str)
    missing = set(meta.index) - set(rna_bc)
    if missing:
        raise ValueError("%d metadata cells are not in the RNA barcodes, e.g. %s" % (len(missing), list(missing)[:3]))
    rng = np.random.default_rng(SEED)
    chosen = []
    for donor in sorted(meta["donor"].unique()):
        idx = np.flatnonzero(meta["donor"].to_numpy() == donor)
        chosen.extend(rng.choice(idx, CELLS_PER_DONOR, replace=False))
    obs = meta.iloc[sorted(chosen)].copy()   # file order: rows arrive in the order the matrix stores them
    pos = pd.Series(np.arange(len(rna_bc)), index=rna_bc.values)
    keep = np.full(len(rna_bc), -1, dtype=np.int64)
    keep[pos[obs.index].to_numpy()] = np.arange(len(obs))
    X, n_cells = read_mtx_selected(os.path.join(d, "GSM5008737_RNA_3P-matrix.mtx.gz"), keep, len(obs))
    if n_cells != len(rna_bc):
        raise ValueError("matrix has %d cells, barcodes %d" % (n_cells, len(rna_bc)))
    apos = pd.Series(np.arange(len(adt_bc)), index=adt_bc.values)
    akeep = np.full(len(adt_bc), -1, dtype=np.int64)
    akeep[apos[obs.index].to_numpy()] = np.arange(len(obs))
    A, _ = read_mtx_selected(os.path.join(d, "GSM5008738_ADT_3P-matrix.mtx.gz"), akeep, len(obs))
    gene_names = genes[1].astype(str) if genes.shape[1] > 1 else genes[0].astype(str)
    var = pd.DataFrame({"gene_id": genes[0].astype(str).values}, index=pd.Index(gene_names.values, name="gene"))
    var.index = ad.utils.make_index_unique(var.index)
    keep_cols = ["donor", "time", "lane", "Batch", "celltype.l1", "celltype.l2", "celltype.l3", "nCount_RNA", "nFeature_RNA"]
    obs = obs[keep_cols].rename(columns={"celltype.l1": "label_l1", "celltype.l2": "label", "celltype.l3": "label_l3",
                                         "Batch": "batch"})
    for c in ["donor", "lane", "batch", "label_l1", "label", "label_l3"]:
        obs[c] = obs[c].astype(str).astype("category")
    obs["time"] = obs["time"].astype(int)
    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    adata.obsm["adt"] = A.toarray().astype(np.float32)
    adata.uns["adt_names"] = list(adt_names)
    return adata


PBMC_RANGES = {
    "Smart-Seq2.pbmc1": (1, 253), "10Xv2.pbmc1": (254, 6697), "10Xv3.pbmc1": (6698, 9919),
    "CEL-Seq2.pbmc1": (9920, 10172), "Drop-seq.pbmc1": (10173, 13394), "inDrop.pbmc1": (13395, 16616),
    "Seq-Well.pbmc1": (16617, 19792), "Smart-Seq2.pbmc2": (19793, 20065), "10Xv2.pbmc2": (20066, 23427),
    "CEL-Seq2.pbmc2": (23428, 23700), "Drop-seq.pbmc2": (23701, 27062), "inDrop.pbmc2": (27063, 30424),
    "Seq-Well.pbmc2": (30425, 30975),
}
PANCREAS_RANGES = {"Baron Human": (1, 5707), "Muraro": (5708, 7261), "Segerstolpe": (7262, 8701), "Xin": (8702, 10150)}


def read_dense_csv(path, chunk=1000):
    with open(path, encoding="utf-8") as f:
        genes = [g.strip('"') for g in f.readline().rstrip("\n").split(",")[1:]]
    blocks, cells = [], []
    for df in pd.read_csv(path, index_col=0, chunksize=chunk, engine="c"):
        blocks.append(sp.csr_matrix(df.to_numpy().astype(np.float32)))
        cells.extend(df.index.astype(str))
    return sp.vstack(blocks).tocsr(), cells, genes


def by_ranges(n, ranges):
    out = np.empty(n, dtype=object)
    for name, (a, b) in ranges.items():
        out[a - 1:b] = name
    if any(v is None for v in out):
        raise ValueError("rows outside the known ranges")
    return out


def build_pbmcbench():
    d = os.path.join(RAW, "pbmcbench")
    X, cells, genes = read_dense_csv(os.path.join(d, "Marker_Genes_Classifiers_data.csv"))
    labels = pd.read_csv(os.path.join(d, "Marker_Genes_Classifiers_Labels.csv"))["x"].astype(str).to_numpy()
    ds = by_ranges(len(cells), PBMC_RANGES)
    obs = pd.DataFrame({"label": labels, "dataset": ds}, index=pd.Index(cells, name="cell"))
    obs["protocol"] = [x.split(".")[0] for x in ds]
    obs["sample"] = [x.split(".")[1] for x in ds]
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene")))


def build_pancreas():
    d = os.path.join(RAW, "pancreas")
    X, cells, genes = read_dense_csv(os.path.join(d, "Combined_HumanPancreas_data.csv"))
    labels = pd.read_csv(os.path.join(d, "Labels.csv"))["x"].astype(str).to_numpy()
    obs = pd.DataFrame({"label": labels, "study": by_ranges(len(cells), PANCREAS_RANGES)},
                       index=pd.Index(ad.utils.make_index_unique(pd.Index(cells)), name="cell"))
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene")))


def summary(adata, group_col):
    X = adata.X
    s = {"cells": int(adata.n_obs), "genes_in_table": int(adata.n_vars),
         "genes_detected": int((X.getnnz(axis=0) > 0).sum()),
         "median_genes_per_cell": float(np.median(np.diff(X.indptr))),
         "median_counts_per_cell": float(np.median(np.asarray(X.sum(axis=1)).ravel())),
         "labels": {k: int(v) for k, v in adata.obs["label"].value_counts().sort_index().items()},
         "groups": {}}
    for g, idx in adata.obs.groupby(group_col, observed=True).indices.items():
        s["groups"][str(g)] = {"cells": int(len(idx)),
                               "labels": {k: int(v) for k, v in adata.obs["label"].iloc[idx].value_counts().sort_index().items() if v > 0}}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["hao", "pbmcbench", "pancreas"], required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    adata = {"hao": build_hao, "pbmcbench": build_pbmcbench, "pancreas": build_pancreas}[a.group]()
    path = os.path.join(OUT, a.group + ".h5ad")
    adata.write_h5ad(path)
    s = summary(adata, {"hao": "donor", "pbmcbench": "dataset", "pancreas": "study"}[a.group])
    if a.group == "hao":
        s["label_l1"] = {k: int(v) for k, v in adata.obs["label_l1"].value_counts().sort_index().items()}
        s["cells_per_donor_chosen"] = CELLS_PER_DONOR
        s["adt_antibodies"] = len(adata.uns["adt_names"])
    s["h5ad_bytes"] = os.path.getsize(path)
    with open(os.path.join(RESULTS, "data_summary_%s.json" % a.group), "w", encoding="utf-8", newline="\n") as f:
        json.dump(s, f, indent=1)
    print("wrote %s: %d cells x %d genes in %.0f s" % (os.path.relpath(path, ROOT), adata.n_obs, adata.n_vars,
                                                       time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
