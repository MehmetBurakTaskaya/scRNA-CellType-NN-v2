"""Shared pieces of the second version: data loading, the leakage-free preprocessing (as in the first
version), PCA and Harmony, the models, the novelty detector and the metric.

Everything fitted on cells (highly variable genes, per-gene moments, PCA, the novelty threshold) is fitted
on training cells only. The one exception, declared in advance, is Harmony: it corrects training and test
embeddings together and so sees the test cells' expression, never their labels.
"""

import os

THREADS = 8
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import torch  # before pandas: on this machine torch's DLLs fail to load when pandas comes first
torch.set_num_threads(THREADS)

import hashlib
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, NearestNeighbors
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
PRED_DIR = os.path.join(RESULTS, "predictions")

N_HVG = 2000
TARGET_SUM = 1e4
CLIP = 10.0
MIN_CELLS = 10
UNKNOWN = "Unknown"
PROB_THRESHOLD = 0.7
N_PCS = 50

DONORS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
TRAIN_PROTOCOLS = ["10Xv2", "Drop-seq", "inDrop", "Seq-Well"]
TEST_PROTOCOLS = TRAIN_PROTOCOLS + ["Smart-Seq2", "CEL-Seq2"]
STUDIES = ["Baron Human", "Muraro", "Segerstolpe", "Xin"]

C_GRID = [0.01, 0.1, 1.0]
LR_C_FIXED = 1.0
SVM_C = 0.01
KNN_K = 5
MLP_GRID = [{"hidden": [256], "dropout": 0.2}, {"hidden": [256], "dropout": 0.5},
            {"hidden": [512, 128], "dropout": 0.2}, {"hidden": [512, 128], "dropout": 0.5}]
MLP_DEFAULT = MLP_GRID[0]
MLP_FIXED = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 50, "patience": 5}
MLP_SEEDS = [0, 1, 2]


# ----------------------------------------------------------------------------------------- data

def load(name):
    return ad.read_h5ad(os.path.join(PROCESSED, name + ".h5ad"))


EXCLUDED_LABELS = ["Doublet"]   # not a cell type; the benchmark removed doublets before every experiment


def load_hao():
    a = load("hao")
    return a[~a.obs["label"].astype(str).isin(EXCLUDED_LABELS).values].copy()


def subset(adata, mask):
    return adata[np.asarray(mask)].copy()


def labels(adata, col="label"):
    return adata.obs[col].astype(str).to_numpy()


def trainable_classes(y):
    s = pd.Series(y).value_counts()
    return sorted(s[s >= MIN_CELLS].index)


def keep_trainable(adata, col="label"):
    y = labels(adata, col)
    classes = trainable_classes(y)
    return subset(adata, np.isin(y, classes)), classes


def inner_donor(test_donor):
    """The training donor that follows the test donor in cyclic order (W3)."""
    i = DONORS.index(test_donor)
    return DONORS[(i + 1) % len(DONORS)]


def random_split(n, frac, seed):
    rng = np.random.default_rng(seed)
    val = np.zeros(n, dtype=bool)
    val[rng.choice(n, max(1, int(round(frac * n))), replace=False)] = True
    return ~val, val


# ---------------------------------------------------------------------------------- preprocessing

def lognorm(counts):
    X = sp.csr_matrix(counts, dtype=np.float32, copy=True)
    totals = np.asarray(X.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("a cell has no counts")
    X = (sp.diags((TARGET_SUM / totals).astype(np.float32)) @ X).tocsr()
    np.log1p(X.data, out=X.data)
    return X


class Preprocessor:
    """normalise -> log1p -> 2,000 HVG -> standardise; HVG and moments fitted on training cells only."""

    def __init__(self, n_hvg=N_HVG):
        self.n_hvg = n_hvg

    def fit(self, adata):
        L = lognorm(adata.X)
        detected = np.asarray((L > 0).sum(axis=0)).ravel() > 0
        tmp = ad.AnnData(X=L[:, detected], var=pd.DataFrame(index=adata.var_names[detected]))
        sc.pp.highly_variable_genes(tmp, flavor="seurat", n_top_genes=self.n_hvg)
        chosen = set(tmp.var_names[tmp.var["highly_variable"].values])
        self.genes_all = list(adata.var_names)
        self.gene_index = np.array([i for i, g in enumerate(self.genes_all) if g in chosen])
        self.genes = [self.genes_all[i] for i in self.gene_index]
        H = L[:, self.gene_index].toarray()
        self.mean = H.mean(axis=0)
        sd = H.std(axis=0)
        sd[sd == 0] = 1.0
        self.std = sd
        return self

    def transform(self, adata):
        if list(adata.var_names) != self.genes_all:
            raise ValueError("gene order differs from the training cells")
        H = lognorm(adata.X)[:, self.gene_index].toarray()
        Z = (H - self.mean) / self.std
        np.clip(Z, -CLIP, CLIP, out=Z)
        return Z.astype(np.float32)


def pca_fit(X_train, seed=0):
    return PCA(n_components=N_PCS, svd_solver="randomized", random_state=seed).fit(X_train)


def harmony(Z_train, Z_test, seed=0):
    """Correct training and test PCA embeddings together; batch = training vs test cells (W4)."""
    import harmonypy
    Z = np.vstack([Z_train, Z_test]).astype(np.float64)
    meta = pd.DataFrame({"batch": ["train"] * len(Z_train) + ["test"] * len(Z_test)})
    ho = harmonypy.run_harmony(Z, meta, ["batch"], random_state=seed, verbose=False)
    C = np.asarray(ho.Z_corr).T.astype(np.float32)
    return C[:len(Z_train)], C[len(Z_train):]


# ------------------------------------------------------------------------------------------ models

def make_model(name, param=None):
    if name == "logreg":
        return LogisticRegression(C=param, max_iter=2000)
    if name == "svm":
        return LinearSVC(C=param, dual=True, max_iter=10000, random_state=0)
    if name == "nearest_centroid":
        return NearestCentroid()
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=param)
    raise ValueError(name)


class MLP(torch.nn.Module):
    def __init__(self, n_in, hidden, n_out, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, n_out))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(X, y, classes, hidden, dropout, seed, epochs=None, X_val=None, y_val=None):
    """With a validation set: early stopping on validation loss, best weights restored.
    Without one: exactly `epochs` epochs. Returns (model, best_epoch)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    index = {c: i for i, c in enumerate(classes)}
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.tensor([index[c] for c in y], dtype=torch.long)
    model = MLP(X.shape[1], hidden, len(classes), dropout)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_FIXED["lr"], weight_decay=MLP_FIXED["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss()
    if X_val is not None:
        keep = np.isin(y_val, classes)
        Xv = torch.from_numpy(np.ascontiguousarray(X_val[keep], dtype=np.float32))
        yv = torch.tensor([index[c] for c in np.asarray(y_val)[keep]], dtype=torch.long)
    n_epochs = epochs if epochs is not None else MLP_FIXED["max_epochs"]
    best, best_epoch, best_state, wait = np.inf, 0, None, 0
    for epoch in range(1, n_epochs + 1):
        model.train()
        order = torch.randperm(len(yt), generator=gen)
        for start in range(0, len(order), MLP_FIXED["batch_size"]):
            b = order[start:start + MLP_FIXED["batch_size"]]
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                v = loss_fn(model(Xv), yv).item()
            if v < best:
                best, best_epoch, wait = v, epoch, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                wait += 1
                if wait >= MLP_FIXED["patience"]:
                    break
    if X_val is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    model.eval()
    return model, best_epoch


def mlp_proba(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))), dim=1).numpy()


def proba_predict(proba, classes, threshold=None):
    pred = np.asarray(classes, dtype=object)[proba.argmax(axis=1)]
    top = proba.max(axis=1)
    if threshold is not None:
        pred = pred.copy()
        pred[top < threshold] = UNKNOWN
    return pred, top


class DistanceDetector:
    """Novelty by distance (W11): mean distance to the 10 nearest training cells in PCA space; the
    threshold is the 99th percentile of that distance for held-out calibration cells."""

    def __init__(self, k=10, quantile=0.99):
        self.k, self.quantile = k, quantile

    def fit(self, Z_fit, Z_cal):
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(Z_fit)
        self.threshold = float(np.quantile(self.score(Z_cal), self.quantile))
        return self

    def score(self, Z):
        d, _ = self.nn.kneighbors(Z)
        return d.mean(axis=1)

    def flag(self, Z):
        return self.score(Z) > self.threshold


# ------------------------------------------------------------------------------------------ metric

def evaluate(y_true, y_pred, train_classes, classes=None):
    """The first version's median F1: test cells of untrained classes removed; Unknown left out of both
    precision and recall and reported as % unlabeled; median over trained classes with >= 10 test cells."""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    trained = np.isin(y_true, list(train_classes))
    yt, yp = y_true[trained], y_pred[trained]
    counts = pd.Series(yt).value_counts()
    if classes is None:
        classes = sorted(c for c in train_classes if counts.get(c, 0) >= MIN_CELLS)
    assigned = yp != UNKNOWN
    f1 = f1_score(yt[assigned], yp[assigned], labels=list(classes), average=None, zero_division=0)
    return {"median_f1": float(np.median(f1)), "macro_f1": float(np.mean(f1)),
            "f1": {c: float(v) for c, v in zip(classes, f1)},
            "accuracy": float(np.mean(yt[assigned] == yp[assigned])) if assigned.any() else 0.0,
            "pct_unlabeled": float(100 * (1 - assigned.mean())), "n_evaluated": int(trained.sum()),
            "n_removed_untrained_class": int((~trained).sum()), "classes": list(classes)}


# ------------------------------------------------------------------------------------- freezing

FROZEN_CODE = ["scripts/pipeline.py", "scripts/05_experiment_a.py", "scripts/06_experiment_b.py",
               "scripts/07_experiment_c.py", "scripts/08_novelty.py", "scripts/09_learning_curve.py"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    return {p: sha256_file(os.path.join(ROOT, p)) for p in FROZEN_CODE}


def check_frozen():
    import json
    with open(os.path.join(RESULTS, "frozen_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    now = code_hashes()
    changed = [p for p, h in cfg["code_sha256"].items() if now.get(p) != h]
    if changed:
        raise SystemExit("code changed since the configuration was frozen: %s" % ", ".join(changed))
    return cfg


def guard_once(path):
    """Each test prediction file is written once (W15)."""
    if os.path.exists(path):
        raise SystemExit("%s exists: this test set was already predicted" % path)


def write_json(obj, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
