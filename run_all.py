"""The single command. Rebuilds every table and figure.

    python run_all.py                 analysis, tables and figures from the stored predictions (seconds)
    python run_all.py --from-scratch  everything: downloads (about 1.4 GB), conversion, tests, all experiments
                                      and the analysis (a few hours on a laptop CPU)

--from-scratch keeps the frozen configuration in results/ (the experiments refuse to run if their code has
changed since it was frozen), deletes the stored predictions and per-experiment results so that they are
regenerated rather than reused, and runs each experiment step as its own process.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DONORS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
TRAIN = ["10Xv2", "Drop-seq", "inDrop", "Seq-Well"]

LIGHT = [
    ("data dictionary tables", ["scripts/03_summary_tables.py"]),
    ("analysis", ["scripts/10_analysis.py"]),
    ("tables", ["scripts/11_tables.py"]),
    ("figures", ["scripts/12_figures.py"]),
]


def heavy():
    steps = []
    for g in ("pbmcbench", "pancreas", "hao"):
        steps.append(("download %s" % g, ["scripts/01_download_data.py", "--group", g]))
    for g in ("pbmcbench", "pancreas", "hao"):
        steps.append(("convert %s" % g, ["scripts/02_build_anndata.py", "--group", g]))
    steps.append(("tests", ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]))
    steps.append(("CLEAR", None))
    for arm in ("pca", "harmony"):
        for p in TRAIN:
            steps.append(("B %s %s" % (arm, p), ["scripts/06_experiment_b.py", "--arm", arm, "--train", p]))
    steps.append(("C pancreas", ["scripts/07_experiment_c.py"]))
    for t in ("t_cells", "cd4_t", "cd4_tem"):
        steps.append(("novelty %s" % t, ["scripts/08_novelty.py", "--task", t]))
    for d in DONORS:
        steps.append(("A donor %s" % d, ["scripts/05_experiment_a.py", "--donor", d]))
    for r in ("0", "1", "2"):
        steps.append(("learning curve %s" % r, ["scripts/09_learning_curve.py", "--repeat", r]))
    return steps


def clear():
    for p in glob.glob(os.path.join(ROOT, "results", "predictions", "*.csv")):
        os.remove(p)
    for d in ("a", "b", "novelty", "learning_curve"):
        shutil.rmtree(os.path.join(ROOT, "results", d), ignore_errors=True)
    for f in ("c.json", "analysis.json"):
        if os.path.exists(os.path.join(ROOT, "results", f)):
            os.remove(os.path.join(ROOT, "results", f))


def run(label, args):
    print("\n=== %s" % label, flush=True)
    t0 = time.time()
    cmd = [PY] + args if args[0] == "-m" else [PY, "-I"] + args
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit("FAILED (%s): exit %d" % (label, proc.returncode))
    print("--- %s: %.0f s" % (label, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.from_scratch:
        for label, step in heavy():
            if step is None:
                clear()
            else:
                run(label, step)
    for label, step in LIGHT:
        run(label, step)
    print("\nall done in %.1f min" % ((time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
