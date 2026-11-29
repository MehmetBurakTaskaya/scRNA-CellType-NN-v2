"""Markdown tables from results/analysis.json. Nothing is fitted or predicted.

    python scripts/11_tables.py      -> results/table_*.md
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
NAME = {"logreg": "Logistic regression", "svm": "Linear SVM", "nearest_centroid": "Nearest centroid",
        "knn": "kNN (k = 5)", "mlp": "MLP (3 seeds)"}
ORDER = ["logreg", "svm", "nearest_centroid", "knn", "mlp"]


def verdict_row(label, v):
    return "| %s | %+.3f | [%+.3f, %+.3f] | %s | %s | %d of %d |" % (
        label, v["mean"], v["ci_low"], v["ci_high"], v["verdict"], "yes" if v["within_equivalence_margin"] else "no",
        v["mlp_better_in"], v["n"])


def table_a(a):
    donors = [r["donor"] for r in a["per_donor"]]
    L = ["## A. Leave one donor out (Hao et al. 10x 3', level-2 labels)\n",
         "Median F1 on each held-out donor; each column is one fold.\n",
         "| Model | " + " | ".join(donors) + " | Mean |", "|---|" + "---|" * (len(donors) + 1)]
    for k in ORDER:
        L.append("| %s | %s | **%.3f** |" % (NAME[k], " | ".join("%.3f" % r[k] for r in a["per_donor"]), a["mean"][k]))
    L += ["| Classes in the median | %s | |" % " | ".join(str(r["n_classes"]) for r in a["per_donor"]),
          "| LR C chosen | %s | |" % " | ".join(str(r["logreg_C"]) for r in a["per_donor"]),
          "| MLP chosen | %s | |" % " | ".join("%s / %.1f, %d ep" % ("x".join(map(str, r["mlp_config"]["hidden"])),
                                                                    r["mlp_config"]["dropout"], r["mlp_epochs"])
                                                for r in a["per_donor"]),
          "", "Differences over the eight donors (t interval, 95 %):\n",
          "| Comparison | Mean | 95 % interval | Verdict | Inside ±0.02 | MLP better |", "|---|---|---|---|---|---|",
          verdict_row("MLP − logistic regression (level 2)", a["mlp_minus_logreg"]),
          verdict_row("MLP − linear SVM (level 2)", a["mlp_minus_svm"]),
          verdict_row("MLP − logistic regression (level 1)", a["level1"]["mlp_minus_logreg"]),
          verdict_row("MLP − linear SVM (level 1)", a["level1"]["mlp_minus_svm"]),
          "", "Median training time per fold (s): " + ", ".join(
              "%s %.1f" % (NAME[k], v) for k, v in a["fit_seconds_median"].items()) +
          ", MLP %.1f (per seed). Measured on a shared machine." % a["mlp_fit_seconds_median"]]
    return "\n".join(L) + "\n"


def table_t(a):
    L = ["## Naive and memory T cells (A)\n",
         "Mean F1 over the donors where the class had at least 10 test cells, and the CD45RA / CD45RO protein of "
         "each label (median centred log ratio over the 228 antibodies).\n",
         "| Label | Logistic regression F1 | MLP F1 | CD45RA protein | CD45RO protein | Cells |", "|---|---|---|---|---|---|"]
    for t, p in a["protein"].items():
        L.append("| %s | %s | %s | %+.2f | %+.2f | %d |" % (
            t, "%.3f" % a["per_class_mean_f1"]["logreg"][t] if t in a["per_class_mean_f1"]["logreg"] else "–",
            "%.3f" % a["per_class_mean_f1"]["mlp"][t] if t in a["per_class_mean_f1"]["mlp"] else "–",
            p["CD45RA"], p["CD45RO"], p["n"]))
    labs = list(a["t_subset_confusion"]["logreg"].keys())
    cols = labs + ["other"]
    L += ["", "Where each T subset goes, logistic regression (row fractions, all folds):\n",
          "| Label \\ predicted | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for r in labs:
        L.append("| %s | %s |" % (r, " | ".join("%.2f" % a["t_subset_confusion"]["logreg"][r][c] for c in cols)))
    return "\n".join(L) + "\n"


def table_b(b):
    L = ["## B. Batch correction on the first version's protocol grid (PbmcBench)\n",
         "| Arm | Median drop (12 pairs) | Median gap between models | Diagonal median F1 |", "|---|---|---|---|"]
    for arm in ("pca", "harmony"):
        x = b[arm]
        L.append("| %s | %.3f | %.3f | %.3f |" % ("PCA, no correction" if arm == "pca" else "Harmony", x["median_drop"],
                                                 x["median_model_gap"], x["diagonal_median"]))
    L += ["", "Verdict (fixed in advance): **%s** (diagonal cost %+.3f)." % (b["verdict"], b["diagonal_cost"]), ""]
    for arm in ("pca", "harmony"):
        L += ["### %s: median F1, mean of logistic regression, linear SVM and MLP\n" % ("PCA" if arm == "pca" else "Harmony"),
              "| Train \\ test | 10Xv2 | Drop-seq | inDrop | Seq-Well | Smart-Seq2 | CEL-Seq2 |", "|---|---|---|---|---|---|---|"]
        for tr in ["10Xv2", "Drop-seq", "inDrop", "Seq-Well"]:
            vals = []
            for te in ["10Xv2", "Drop-seq", "inDrop", "Seq-Well", "Smart-Seq2", "CEL-Seq2"]:
                g = b[arm]["grid"]["%s->%s" % (tr, te)]
                s = "%.3f" % ((g["logreg"] + g["svm"] + g["mlp"]) / 3)
                vals.append("**%s**" % s if tr == te else s)
            L.append("| %s | %s |" % (tr, " | ".join(vals)))
        L.append("")
    return "\n".join(L) + "\n"


def table_c(c):
    studies = list(c["per_study"])
    L = ["## C. Leave one pancreas study out\n", "| Model | " + " | ".join(studies) + " | Mean |",
         "|---|" + "---|" * (len(studies) + 1)]
    for k in ORDER:
        L.append("| %s | %s | **%.3f** |" % (NAME[k], " | ".join("%.3f" % c["per_study"][s][k] for s in studies), c["mean"][k]))
    L += ["", "MLP above logistic regression in %d of %d studies, above the linear SVM in %d of %d." % (
        c["mlp_better_than_logreg_in"], c["n_studies"], c["mlp_better_than_svm_in"], c["n_studies"])]
    return "\n".join(L) + "\n"


def table_novelty(n):
    L = ["## Unseen cell types (donors P1-P6 trained, P7 and P8 tested)\n",
         "| Left out | Method | Unseen called Unknown (%) | Known called Unknown (%) | Separation | Known median F1 |",
         "|---|---|---|---|---|---|"]
    label = {"logreg": "LR, probability < 0.7", "mlp": "MLP, probability < 0.7", "distance": "Distance detector + LR"}
    for t, r in n["tasks"].items():
        for m in ("logreg", "mlp", "distance"):
            x = r["methods"][m]
            L.append("| %s | %s | %.1f | %.1f | %+.1f | %.3f |" % (", ".join(r["left_out"]), label[m], x["unseen_called_unknown"],
                                                                 x["known_called_unknown"], x["separation"], x["known_median_f1"]))
    L += ["", "Verdict (fixed in advance): **%s** (distance beats the probability rule in %d of 3 tasks)." % (
        n["verdict"], n["distance_beats_probability_in"])]
    return "\n".join(L) + "\n"


def table_curve(lc_dir):
    reps = []
    for r in (0, 1, 2):
        with open(os.path.join(lc_dir, "repeat_%d.json" % r), encoding="utf-8") as f:
            reps.append(json.load(f))
    sizes = [row["n"] for row in reps[0]["rows"]]
    L = ["## Learning curve (train on donors P1-P6, evaluate on P7)\n",
         "| Training cells | Classes trained / in the median | Logistic regression | Linear SVM | MLP "
         "| MLP − best linear (per repeat) | Fit seconds, LR / SVM / MLP |",
         "|---|---|---|---|---|---|---|"]
    for i, n in enumerate(sizes):
        rows = [rep["rows"][i] for rep in reps]
        mean = lambda k: sum(r[k] for r in rows) / 3  # noqa: E731
        L.append("| %s | %d / %d | %.3f | %.3f | %.3f | %s | %.1f / %.1f / %.1f |" % (
            "{:,}".format(n), rows[0]["n_classes"], rows[0]["n_eval_classes"], mean("logreg"), mean("svm"),
            mean("mlp"), ", ".join("%+.3f" % (r["mlp"] - max(r["logreg"], r["svm"])) for r in rows),
            mean("logreg_fit_seconds"), mean("svm_fit_seconds"), mean("mlp_fit_seconds")))
    ahead = all(r["mlp"] > max(r["logreg"], r["svm"]) for i in (-2, -1) for r in (rep["rows"][i] for rep in reps))
    L.append("\nVerdict (fixed in advance): the network %s (it would need to beat the better linear model in "
             "all three repeats at the two largest sizes)." % ("**pulls ahead**" if ahead else "**does not pull ahead**"))
    L.append("\nMeans over three repeats (seed = repeat). The largest size is the whole pool (%s cells of trainable "
             "types) in every repeat; there only the MLP's seed differs." % "{:,}".format(reps[0]["rows"][-1]["n_trained_cells"]))
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(RES, "analysis.json"), encoding="utf-8") as f:
        an = json.load(f)
    out = {}
    if an["A"]:
        out["table_a.md"] = table_a(an["A"])
        out["table_t_subsets.md"] = table_t(an["A"])
    if an["B"]:
        out["table_b.md"] = table_b(an["B"])
    if an["C"]:
        out["table_c.md"] = table_c(an["C"])
    if an["novelty"]:
        out["table_novelty.md"] = table_novelty(an["novelty"])
    if an["learning_curve"]:
        out["table_learning_curve.md"] = table_curve(os.path.join(RES, "learning_curve"))
    for name, text in out.items():
        with open(os.path.join(RES, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
