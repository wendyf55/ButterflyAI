"""choose_cutoff.py: how the plant classifier's "unsure" cut-off was chosen (Methods + Results 3.2).

Rule (agreed 2026-10-27, before the final plant model existed): the lowest cut-off on the model's
highest softmax score that gives >= 97% accuracy on the PLAIN flower photos it keeps, using the
out-of-fold predictions of cross-validation run multiclass_xval_2026-10-20_1536. Plain photos only,
because they are real photographs and harder than the composites. No test set is read here.

Reads saved predictions only (no TensorFlow). Writes plant_id_model/results/cutoff_selection/
(overwritten each run; the input never changes):
  cutoff_choice.json        the cut-off for 95 / 97 / 98% targets (97% is the one used), share kept
  cutoff_curve_xval.csv     accuracy on kept + share kept at every cut-off, plain photos
  cutoff_curve_xval.png/pdf the figure for Results 3.2
  per_species_xval.csv      Table S__: per-species precision / recall / F1, mean +- SD across folds,
                            for plain photos, composites and all images
  run_info.json

The pipeline and test script use 0.952: the exact value (0.9515) rounded up to three decimals.
"""
import json
import platform
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
XVAL_RUN = MODULE_DIR / "results" / "multiclass_xval_2026-10-20_1536"
OUT = MODULE_DIR / "results" / "cutoff_selection"
KIND = "plain"
TARGET = 0.97                 # the pre-set rule
OTHER_TARGETS = [0.95, 0.98]  # reported for context only
USED_CUTOFF = 0.952           # what the pipeline and test script use (0.9515 rounded up)

OUT.mkdir(parents=True, exist_ok=True)
p = pd.read_csv(XVAL_RUN / "predictions.csv")
p["right"] = p["label"] == p["predicted"]
d = p[p["kind"] == KIND]
species = sorted(p["label"].unique())


def lowest_cutoff(df, target):
    """Lowest observed top score t such that accuracy on {top_score >= t} >= target."""
    df = df.sort_values("top_score", ascending=False)
    acc_on_kept = df["right"].cumsum() / np.arange(1, len(df) + 1)   # keep the top i photos
    ok = df["top_score"].values[(acc_on_kept >= target).values]
    # every kept set from the top down to this score reaches the target; take the lowest such score
    # whose own kept set (ties included) still reaches it
    for t in np.sort(np.unique(ok)):
        if df.loc[df["top_score"] >= t, "right"].mean() >= target:
            return float(t)


choice = {"rule": f"lowest cut-off with >= {TARGET:.0%} accuracy on kept {KIND} photos (xval out-of-fold)",
          "xval_run": XVAL_RUN.name, "n_photos": len(d), "accuracy_without_cutoff": d["right"].mean(), "targets": {}}
for target in sorted([TARGET] + OTHER_TARGETS):
    t = lowest_cutoff(d, target)
    kept = d["top_score"] >= t
    choice["targets"][f"{target:.2f}"] = {"cutoff": t, "share_kept": kept.mean(), "accuracy_on_kept": d.loc[kept, "right"].mean()}
chosen = choice["targets"][f"{TARGET:.2f}"]["cutoff"]
kept = d["top_score"] >= USED_CUTOFF
choice["used_cutoff"] = {"value": USED_CUTOFF, "share_kept": kept.mean(), "accuracy_on_kept": d.loc[kept, "right"].mean()}
assert USED_CUTOFF >= chosen and round(chosen + 0.0005, 3) >= USED_CUTOFF, (chosen, USED_CUTOFF)
(OUT / "cutoff_choice.json").write_text(json.dumps(choice, indent=2))

# ---- Curve over a grid of cut-offs
grid = np.round(np.arange(0, 1.0001, 0.005), 3)
curve = pd.DataFrame({"cutoff": grid,
                      "share_kept": [(d["top_score"] >= c).mean() for c in grid],
                      "accuracy_on_kept": [d.loc[d["top_score"] >= c, "right"].mean() for c in grid]})
curve.to_csv(OUT / "cutoff_curve_xval.csv", index=False)

# ---- Figure: two proportions on one 0-1 axis; colours = default categorical slots 1-2 (validated palette)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.plot(curve["cutoff"], curve["accuracy_on_kept"], color=BLUE, linewidth=2)
ax.plot(curve["cutoff"], curve["share_kept"], color=ORANGE, linewidth=2)
ax.axvline(USED_CUTOFF, color=INK2, linestyle="--", linewidth=1)
ka, ks = choice["used_cutoff"]["accuracy_on_kept"], choice["used_cutoff"]["share_kept"]
for y, col in [(ka, BLUE), (ks, ORANGE)]:
    ax.plot(USED_CUTOFF, y, "o", markersize=6, color=col, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
ax.text(USED_CUTOFF - 0.015, 0.56, f"cut-off {USED_CUTOFF}:\n{ka:.1%} correct,\n{ks:.1%} labelled",
        ha="right", va="center", color=INK, fontsize=8)
# direct labels (just below each line, at the left where the lines are flat) instead of a legend
ax.text(0.02, curve["share_kept"].iloc[0] - 0.035, "Share of photos labelled", color=INK, fontsize=8.5, va="top")
ax.text(0.02, curve["accuracy_on_kept"].iloc[0] - 0.035, "Accuracy on labelled photos", color=INK, fontsize=8.5, va="top")
ax.set_xlim(0, 1.0)
ax.set_ylim(0.4, 1.02)
ax.set_xlabel("Cut-off on the highest softmax score")
ax.set_ylabel("Proportion of plain flower photos")
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "cutoff_curve_xval.png", dpi=300)
fig.savefig(OUT / "cutoff_curve_xval.pdf")

# ---- Table S__: per-species precision / recall / F1, mean +- SD across folds
rows = []
for kind, df in [("plain", d), ("composite", p[p["kind"] == "composite"]), ("all", p)]:
    per_fold = []
    for fold, g in df.groupby("fold"):
        for s in species:
            called, true = g["predicted"] == s, g["label"] == s
            tp = (called & true).sum()
            prec = tp / called.sum() if called.sum() else np.nan
            rec = tp / true.sum()
            f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
            per_fold.append({"species": s, "fold": fold, "precision": prec, "recall": rec, "f1": f1})
    pf = pd.DataFrame(per_fold).groupby("species")[["precision", "recall", "f1"]].agg(["mean", "std"])
    pf.columns = [f"{m}_{s}" for m, s in pf.columns]
    pf.insert(0, "n", df.groupby("label").size())
    pf.insert(0, "kind", kind)
    rows.append(pf.reset_index())
pd.concat(rows).to_csv(OUT / "per_species_xval.csv", index=False)

(OUT / "run_info.json").write_text(json.dumps({
    "script": Path(__file__).name, "date": datetime.now().isoformat(timespec="seconds"),
    "python": platform.python_version(), "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
    "input": str((XVAL_RUN / "predictions.csv").relative_to(MODULE_DIR.parent))}, indent=2))

print(json.dumps(choice, indent=2))
print(pd.concat(rows).query("kind == 'plain'").round(3).to_string(index=False))
print(f"\nSaved to {OUT.relative_to(MODULE_DIR.parent)}")
