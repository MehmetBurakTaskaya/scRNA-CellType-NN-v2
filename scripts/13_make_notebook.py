"""Write and execute notebook/walkthrough.ipynb: the results in reading order, from the stored files.

    python scripts/13_make_notebook.py

The notebook trains and predicts nothing; it shows the tables and figures and recomputes one number from
the stored predictions as a check. Not part of run_all.py: the executed notebook is versioned.
"""

import os
import sys

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CELLS = [
    ("md", """# Second version: more donors, batch correction, novelty detection, another tissue

Every number below comes from `results/` and every figure from `figures/`; nothing is trained here. The
analysis plan and the limits are in the README."""),
    ("code", """import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
R, F = ROOT / "results", ROOT / "figures"

def table(name):
    display(Markdown((R / name).read_text(encoding="utf-8")))

cfg = json.loads((R / "frozen_config.json").read_text(encoding="utf-8"))
print("configuration frozen:", cfg["frozen"])
display(Image(filename=str(F / "fig0_summary.png")))"""),
    ("md", "## 1. The data"),
    ("code", """table("data_tables.md")"""),
    ("md", """## 2. A: eight donors, one held out at a time

Settings are chosen on a different training donor in every fold; each held-out donor is predicted once."""),
    ("code", """table("table_a.md")
display(Image(filename=str(F / "fig1_donors.png")))"""),
    ("md", "### A check: one fold's median F1, recomputed from its stored predictions"),
    ("code", """fold = json.loads((R / "a" / "fold_P1.json").read_text(encoding="utf-8"))
p = pd.read_csv(R / "predictions" / "a_P1.csv", dtype=str)
from sklearn.metrics import f1_score
import numpy as np
cls = fold["metrics"]["logreg"]["classes"]
f1 = f1_score(p["true"], p["logreg"], labels=cls, average=None, zero_division=0)
print("recomputed %.4f, stored %.4f" % (np.median(f1), fold["metrics"]["logreg"]["median_f1"]))"""),
    ("md", "## 3. Naive and memory T cells, and their protein"),
    ("code", """table("table_t_subsets.md")
display(Image(filename=str(F / "fig2_t_subsets.png")))"""),
    ("md", "## 4. B: does Harmony close the first version's protocol gap?"),
    ("code", """table("table_b.md")
display(Image(filename=str(F / "fig3_harmony_grid.png")))"""),
    ("md", "## 5. C: another tissue (pancreas)"),
    ("code", """table("table_c.md")
display(Image(filename=str(F / "fig4_pancreas.png")))"""),
    ("md", "## 6. More data: the learning curve"),
    ("code", """table("table_learning_curve.md")
display(Image(filename=str(F / "fig5_learning_curve.png")))"""),
    ("md", "## 7. Cell types never seen in training"),
    ("code", """table("table_novelty.md")
display(Image(filename=str(F / "fig6_novelty.png")))"""),
    ("md", """## 8. Post-hoc: why the distance detector failed

Written after the novelty results were seen; exploratory, it changes no verdict. Areas under the ROC curve,
unseen against known test cells, with no threshold (0.5 = chance, below 0.5 = reversed order)."""),
    ("code", """ph = json.loads((R / "posthoc_novelty_residual.json").read_text(encoding="utf-8"))
cols = {"auroc_distance": "distance inside the PCA space", "auroc_residual": "residual outside it",
        "auroc_logreg_uncertainty": "1 - LR max probability",
        "auroc_mlp_uncertainty_mean_of_seeds": "1 - MLP max probability"}
pd.DataFrame({t: {v: round(ph[t][k], 2) for k, v in cols.items()} for t in ("t_cells", "cd4_t", "cd4_tem")}).T"""),
]


def main():
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s) if k == "md" else nbformat.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    os.makedirs(os.path.join(ROOT, "notebook"), exist_ok=True)
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": os.path.join(ROOT, "notebook")}}).execute()
    with open(os.path.join(ROOT, "notebook", "walkthrough.ipynb"), "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    print("wrote notebook/walkthrough.ipynb")
    return 0


if __name__ == "__main__":
    sys.exit(main())
