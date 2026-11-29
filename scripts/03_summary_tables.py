"""Count tables of the data dictionary, from results/data_summary_*.json.

    python scripts/03_summary_tables.py      -> results/data_tables.md
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, "data_summary_%s.json" % name), encoding="utf-8") as f:
        return json.load(f)


def fmt(n):
    return "{:,}".format(n)


def main():
    lines = []
    h = load("hao")
    lines += ["## Hao et al. 2021, 10x 3' CITE-seq (5,000 cells per donor)\n",
              "%s cells x %s genes (%s detected); median %s genes and %s counts per cell; %d antibodies.\n" % (
                  fmt(h["cells"]), fmt(h["genes_in_table"]), fmt(h["genes_detected"]), fmt(int(h["median_genes_per_cell"])),
                  fmt(int(h["median_counts_per_cell"])), h["adt_antibodies"]),
              "| Level-2 label | All | " + " | ".join(sorted(h["groups"])) + " |",
              "|---|---|" + "---|" * len(h["groups"])]
    for lab, n in sorted(h["labels"].items(), key=lambda x: -x[1]):
        lines.append("| %s | %s | %s |" % (lab, fmt(n), " | ".join(str(h["groups"][d]["labels"].get(lab, 0))
                                                                    for d in sorted(h["groups"]))))
    lines += ["", "Level 1: " + ", ".join("%s %s" % (k, fmt(v)) for k, v in sorted(h["label_l1"].items())) + ".", ""]
    p = load("pancreas")
    studies = sorted(p["groups"])
    lines += ["## Human pancreas, combined table of the benchmark (unaligned)\n",
              "%s cells x %s genes.\n" % (fmt(p["cells"]), fmt(p["genes_in_table"])),
              "| Class | " + " | ".join(studies) + " |", "|---|" + "---|" * len(studies)]
    for lab in sorted(p["labels"]):
        lines.append("| %s | %s |" % (lab, " | ".join(str(p["groups"][s]["labels"].get(lab, 0)) for s in studies)))
    b = load("pbmcbench")
    lines += ["", "## PbmcBench (as in the first version)\n",
              "%s cells x %s genes; 13 samples, 7 protocols, 2 donors." % (fmt(b["cells"]), fmt(b["genes_in_table"]))]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(RES, "data_tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
