"""Leakage, split and metric tests for the second version.

    python -m pytest tests -q
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import pipeline as P  # noqa: E402  (imports torch before pandas)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import anndata as ad  # noqa: E402

N_GENES = 400
N_HVG = 50


def synthetic(n_cells, seed, boost_gene=None):
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.5, 2.0, size=N_GENES)
    counts = rng.poisson(base * rng.uniform(0.5, 2.0, size=(n_cells, 1))).astype(np.float32)
    counts[:, 0] += 1
    if boost_gene is not None:
        k = n_cells // 10
        counts[:k, boost_gene] += rng.poisson(20, size=k)
    genes = ["g%03d" % i for i in range(N_GENES)]
    return ad.AnnData(X=counts, obs=pd.DataFrame(index=["s%d_c%d" % (seed, i) for i in range(n_cells)]),
                      var=pd.DataFrame(index=genes))


@pytest.fixture
def train():
    return synthetic(300, seed=1)


def test_hvg_and_moments_come_from_training_cells_only(train):
    pre = P.Preprocessor(n_hvg=N_HVG).fit(train)
    test = synthetic(200, seed=4, boost_gene=7)
    assert "g007" not in pre.genes
    assert "g007" in P.Preprocessor(n_hvg=N_HVG).fit(ad.concat([train, test])).genes
    H = P.lognorm(test.X)[:, pre.gene_index].toarray()
    np.testing.assert_allclose(pre.transform(test), np.clip((H - pre.mean) / pre.std, -P.CLIP, P.CLIP),
                               rtol=1e-5, atol=1e-6)


def test_pca_is_fitted_on_training_cells_only(train):
    pre = P.Preprocessor(n_hvg=N_HVG).fit(train)
    Xtr = pre.transform(train)
    pca = P.pca_fit(Xtr)
    before = pca.components_.copy()
    pca.transform(pre.transform(synthetic(100, seed=9, boost_gene=3)))
    np.testing.assert_array_equal(pca.components_, before)
    np.testing.assert_allclose(pca.mean_, Xtr.mean(axis=0), atol=1e-5)


def test_harmony_never_sees_labels_and_keeps_shapes():
    rng = np.random.default_rng(0)
    Ztr = rng.normal(size=(300, P.N_PCS)).astype(np.float32)
    Zte = (rng.normal(size=(200, P.N_PCS)) + 2.0).astype(np.float32)   # a shifted batch
    a_tr, a_te = P.harmony(Ztr, Zte, seed=0)
    assert a_tr.shape == Ztr.shape and a_te.shape == Zte.shape
    # the shift between the two batches shrinks
    before = np.linalg.norm(Ztr.mean(0) - Zte.mean(0))
    after = np.linalg.norm(a_tr.mean(0) - a_te.mean(0))
    assert after < before
    # the function's only inputs are embeddings: no label argument exists
    import inspect
    assert list(inspect.signature(P.harmony).parameters) == ["Z_train", "Z_test", "seed"]


def test_novelty_threshold_comes_from_calibration_cells():
    rng = np.random.default_rng(1)
    fit = rng.normal(size=(500, 5))
    cal = rng.normal(size=(100, 5))
    det = P.DistanceDetector(k=10).fit(fit, cal)
    assert det.threshold == pytest.approx(np.quantile(det.score(cal), 0.99))
    far = rng.normal(size=(50, 5)) + 8.0
    assert det.flag(far).mean() > 0.9
    assert det.flag(rng.normal(size=(200, 5))).mean() < 0.1


def test_inner_validation_donor_is_never_the_test_donor():
    for d in P.DONORS:
        v = P.inner_donor(d)
        assert v != d and v in P.DONORS
    assert P.inner_donor("P8") == "P1"


def test_metric_follows_the_benchmark_rule():
    y_true = ["A"] * 12 + ["B"] * 12 + ["C"] * 4
    y_pred = (["A"] * 8 + ["B"] * 2 + [P.UNKNOWN] * 2 + ["B"] * 8 + ["A"] * 2 + [P.UNKNOWN] * 2
              + ["A", "B", "A", "B"])
    r = P.evaluate(y_true, y_pred, train_classes=["A", "B"])
    assert r["n_removed_untrained_class"] == 4
    assert r["f1"] == pytest.approx({"A": 0.8, "B": 0.8})
    assert r["pct_unlabeled"] == pytest.approx(100 * 4 / 24)


def test_probability_threshold_marks_unknown():
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    pred, top = P.proba_predict(proba, ["a", "b"], threshold=0.7)
    assert list(pred) == ["a", P.UNKNOWN, "b"]


needs_hao = pytest.mark.skipif(not os.path.exists(os.path.join(P.PROCESSED, "hao.h5ad")),
                               reason="run scripts/02_build_anndata.py --group hao first")


@needs_hao
def test_leave_one_donor_out_splits_are_disjoint():
    a = P.load("hao")
    assert sorted(a.obs["donor"].unique()) == P.DONORS
    assert (a.obs["donor"].value_counts() == 5000).all()
    for d in P.DONORS:
        tr = a.obs_names[(a.obs["donor"] != d).values]
        te = a.obs_names[(a.obs["donor"] == d).values]
        assert not set(tr) & set(te)
