"""Figures from results/analysis.json and the learning-curve files. Nothing is fitted or predicted.

    python scripts/12_figures.py      -> figures/fig0..fig6 (.png and .pdf)

Logistic regression, linear SVM and the MLP keep one colour each (blue, orange, aqua), as in the first
version; the distance detector is violet; other models are grey.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#9a9993"
COLOR = {"logreg": BLUE, "svm": ORANGE, "mlp": AQUA, "nearest_centroid": GREY, "knn": "#c3c2b7", "distance": VIOLET}
NAME = {"logreg": "Logistic regression", "svm": "Linear SVM", "mlp": "MLP", "nearest_centroid": "Nearest centroid",
        "knn": "kNN (k = 5)", "distance": "Distance detector"}
RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2})


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def curve():
    reps = [load(os.path.join("learning_curve", "repeat_%d.json" % r)) for r in (0, 1, 2)]
    sizes = [row["n"] for row in reps[0]["rows"]]
    vals = {k: np.array([[rep["rows"][i][k] for rep in reps] for i in range(len(sizes))]) for k in ("logreg", "svm", "mlp")}
    return sizes, vals


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=200, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def donors_panel(ax, a, models=("logreg", "svm", "mlp")):
    donors = [r["donor"] for r in a["per_donor"]]
    off = np.linspace(-0.22, 0.22, len(models))
    for j, k in enumerate(models):
        ax.scatter(np.arange(len(donors)) + off[j], [r[k] for r in a["per_donor"]], s=34, color=COLOR[k],
                   edgecolor=SURFACE, linewidth=1, label=NAME[k], zorder=3)
    ax.set_xticks(range(len(donors)), donors)
    ax.set_xlabel("Held-out donor")
    ax.set_ylabel("Median F1 (level-2 labels)")
    ygrid(ax)


def fig0(an):
    a, b, n = an["A"], an["B"], an["novelty"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), gridspec_kw={"wspace": 0.42, "width_ratios": [1.2, 0.9, 1.1, 1.1]})
    ax = axes[0]
    donors_panel(ax, a)
    v = a["mlp_minus_logreg"]
    ax.set_title("Eight donors: %s with LR" % ("a tie" if v["verdict"] == "tie" else v["verdict"]), loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, ncol=3)
    ax.text(0, -0.36, "MLP − LR %+.3f [%+.3f, %+.3f]; MLP − SVM %+.3f [%+.3f, %+.3f]" % (
        v["mean"], v["ci_low"], v["ci_high"], a["mlp_minus_svm"]["mean"], a["mlp_minus_svm"]["ci_low"],
        a["mlp_minus_svm"]["ci_high"]), transform=ax.transAxes, fontsize=8, color=INK2)
    ax = axes[1]
    x = np.arange(2)
    drops = [b["pca"]["median_drop"], b["harmony"]["median_drop"]]
    gaps = [b["pca"]["median_model_gap"], b["harmony"]["median_model_gap"]]
    ax.bar(x - 0.18, drops, width=0.34, color=BLUE, edgecolor=SURFACE, linewidth=2, label="Drop when the protocol changes")
    ax.bar(x + 0.18, gaps, width=0.34, color=ORANGE, edgecolor=SURFACE, linewidth=2, label="Gap between the models")
    for xi, d, g in zip(x, drops, gaps):
        ax.text(xi - 0.18, d + 0.003, "%.3f" % d, ha="center", fontsize=8, color=INK2)
        ax.text(xi + 0.18, g + 0.003, "%.3f" % g, ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, ["No correction", "Harmony"])
    ax.set_ylabel("Median F1 difference")
    ax.set_title("Harmony %s" % b["verdict"].replace("the gap", "the protocol gap"), loc="left")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_ylim(0, max(drops + gaps) * 1.45)
    ygrid(ax)
    ax = axes[2]
    sizes, vals = curve()
    for k in ("logreg", "svm", "mlp"):
        ax.plot(sizes, vals[k].mean(axis=1), color=COLOR[k], marker="o", markersize=4, label=NAME[k])
    ax.set_xscale("log")
    shown = [s for s in sizes if s != 20000]  # 20,000 and 30,000 would overlap at this width
    ax.set_xticks(shown, ["{:,}".format(s) for s in shown], rotation=30, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("Training cells (log scale)")
    ax.set_ylabel("Median F1 on donor P7")
    pulls = an["learning_curve"]["network_pulls_ahead"]
    ax.set_title("More data: %s" % ("the MLP pulls ahead" if pulls else "no lead for the MLP"), loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    ygrid(ax)
    ax = axes[3]
    tasks = list(n["tasks"])
    x = np.arange(len(tasks))
    for j, m in enumerate(("logreg", "mlp", "distance")):
        vals_m = [n["tasks"][t]["methods"][m]["separation"] for t in tasks]
        ax.bar(x + (j - 1) * 0.26, vals_m, width=0.25, color=COLOR[m], edgecolor=SURFACE, linewidth=2,
               label={"logreg": "LR, probability < 0.7", "mlp": "MLP, probability < 0.7", "distance": "Distance detector"}[m])
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x, [", ".join(n["tasks"][t]["left_out"]).replace("CD4 T, CD8 T, other T", "all T") + "\nleft out" for t in tasks],
                  fontsize=8)
    ax.set_ylabel("Unseen − known called Unknown (points)")
    ax.set_title("Unseen types: %s" % ("distance detector helps" if n["verdict"].startswith("distance")
                                         else "distance detector fails"), loc="left")
    ax.legend(loc="upper right", fontsize=7.5)
    ygrid(ax)
    save(fig, "fig0_summary")


def fig1(an):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    donors_panel(ax, an["A"], models=("logreg", "svm", "nearest_centroid", "knn", "mlp"))
    ax.set_title("Leave one donor out: every model, every donor", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=5)
    save(fig, "fig1_donors")


def fig2(an):
    a = an["A"]
    conf = a["t_subset_confusion"]["logreg"]
    labs = list(conf)
    cols = labs + ["other"]
    M = np.array([[conf[r][c] for c in cols] for r in labs])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.35, "width_ratios": [1.3, 1]})
    ax.imshow(M, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    ax.set_title("Where each T subset goes (logistic regression)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    p = a["protein"]
    offsets = {"CD4 TCM": (8, -12), "CD4 TEM": (8, 6)}
    for t in labs:
        col = VIOLET if t.startswith("CD4") else "#d55181"   # lineage colours, distinct from the model colours
        mk = "o" if "Naive" in t else ("s" if "TCM" in t else "D")
        bx.scatter(p[t]["CD45RA"], p[t]["CD45RO"], s=70, color=col, marker=mk, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        bx.annotate(t, (p[t]["CD45RA"], p[t]["CD45RO"]), xytext=offsets.get(t, (6, 4)), textcoords="offset points",
                    fontsize=8, color=INK2)
    bx.text(0.98, 0.97, "circle naive\nsquare central memory\ndiamond effector memory\nviolet CD4, pink CD8",
            transform=bx.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    bx.set_xlabel("CD45RA protein (median CLR)")
    bx.set_ylabel("CD45RO protein (median CLR)")
    bx.set_title("The labels follow the protein", loc="left")
    ygrid(bx)
    save(fig, "fig2_t_subsets")


def fig3(an):
    b = an["B"]
    trains = ["10Xv2", "Drop-seq", "inDrop", "Seq-Well"]
    tests = trains + ["Smart-Seq2", "CEL-Seq2"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"wspace": 0.12})
    for ax, arm, title in ((axes[0], "pca", "No correction (PCA)"), (axes[1], "harmony", "Harmony")):
        M = np.array([[np.mean([b[arm]["grid"]["%s->%s" % (r, c)][k] for k in ("logreg", "svm", "mlp")]) for c in tests]
                      for r in trains])
        ax.imshow(M, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.62 else INK)
                if trains[i] == tests[j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.4))
        ax.set_xticks(range(len(tests)), tests, rotation=35, ha="right")
        ax.set_yticks(range(len(trains)), trains if ax is axes[0] else [])
        ax.set_title(title + " — mean of LR, SVM, MLP", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "fig3_harmony_grid")


def fig4(an):
    c = an["C"]
    studies = list(c["per_study"])
    models = ("logreg", "svm", "nearest_centroid", "knn", "mlp")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(studies))
    for j, k in enumerate(models):
        ax.bar(x + (j - 2) * 0.16, [c["per_study"][s][k] for s in studies], width=0.15, color=COLOR[k], edgecolor=SURFACE,
               linewidth=1.5, label=NAME[k])
    ax.set_xticks(x, ["%s held out" % s for s in studies])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Median F1 (alpha, beta, delta, gamma)")
    ax.set_title("Pancreas: one study held out at a time", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5, ncol=5)
    ygrid(ax)
    save(fig, "fig4_pancreas")


def fig5(an):
    sizes, vals = curve()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k in ("logreg", "svm", "mlp"):
        ax.fill_between(sizes, vals[k].min(axis=1), vals[k].max(axis=1), color=COLOR[k], alpha=0.15, linewidth=0)
        ax.plot(sizes, vals[k].mean(axis=1), color=COLOR[k], marker="o", markersize=5, label=NAME[k])
    ax.set_xscale("log")
    ax.set_xticks(sizes, ["{:,}".format(s) for s in sizes], rotation=30)
    ax.minorticks_off()
    ax.set_xlabel("Training cells from donors P1-P6 (log scale)")
    ax.set_ylabel("Median F1 on donor P7")
    ax.set_title("Learning curve (mean and range of three subsamples)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    ygrid(ax)
    save(fig, "fig5_learning_curve")


def fig6(an):
    n = an["novelty"]
    tasks = list(n["tasks"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"wspace": 0.25})
    for ax, key, title in ((axes[0], "unseen_called_unknown", "Unseen cells called Unknown"),
                           (axes[1], "known_called_unknown", "Known cells wrongly called Unknown")):
        x = np.arange(len(tasks))
        for j, m in enumerate(("logreg", "mlp", "distance")):
            v = [n["tasks"][t]["methods"][m][key] for t in tasks]
            ax.bar(x + (j - 1) * 0.26, v, width=0.25, color=COLOR[m], edgecolor=SURFACE, linewidth=2,
                   label={"logreg": "LR, probability < 0.7", "mlp": "MLP, probability < 0.7", "distance": "Distance detector"}[m])
            for xi, vi in zip(x + (j - 1) * 0.26, v):
                ax.text(xi, vi + 1.5, "%.0f" % vi, ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [", ".join(n["tasks"][t]["left_out"]).replace("CD4 T, CD8 T, other T", "all T") + "\nleft out"
                          for t in tasks], fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("% of cells")
        ax.set_title(title, loc="left")
        ygrid(ax)
    axes[0].legend(loc="upper left", fontsize=7.5)
    save(fig, "fig6_novelty")


def main():
    an = load("analysis.json")
    for f, need in ((fig0, ("A", "B", "novelty", "learning_curve")), (fig1, ("A",)), (fig2, ("A",)), (fig3, ("B",)),
                    (fig4, ("C",)), (fig5, ("learning_curve",)), (fig6, ("novelty",))):
        if all(an.get(k) for k in need):
            f(an)
            print("drew", f.__name__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
