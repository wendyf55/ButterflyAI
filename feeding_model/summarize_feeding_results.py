"""summarize_feeding_results.py: the feeding-classifier numbers reported in the paper (Results 3.1).

Reads saved outputs only (no TensorFlow, no images), so it reproduces Tables 2 and 3 exactly:
  - Table 2: five-fold cross-validation of the baseline (real photos only) and CPDA models,
    on real photos and on the CPDA images in the validation folds (mean +- SD across folds)
  - the exact McNemar test between the two models on the real photos (pooled out-of-fold predictions)
  - Table 3: the final CPDA model on the held-out test sets, with 95% Wilson confidence intervals

Writes feeding_model/results/paper_feeding_summary/ (overwritten each run; the inputs never change):
  table2_xval.csv, cpda_images_per_fold.csv, mcnemar_real_photos.json, table3_test.csv, summary.md, run_info.json

Run from the repo root:  python feeding_model/summarize_feeding_results.py
"""
import json
import platform
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
RESULTS = MODULE_DIR / "results"
XVAL_BASELINE = RESULTS / "xval_2026-10-01_1043_real_only"   # superimposed images left out of TRAINING only
XVAL_CPDA = RESULTS / "xval_2026-10-01_1119"                 # real + superimposed (the final recipe)
TEST_RUN = RESULTS / "test_feeding_final_real_and_super_2026-10-01"
OUT = RESULTS / "paper_feeding_summary"
CLASSES = ["F", "N"]   # y = 0 feeding, 1 non-feeding (same as training)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def fold_metrics(df):
    """Accuracy and per-class precision/recall for one fold's predictions."""
    t, p = df["y_true"].values, df["y_pred"].values
    row = {"accuracy": (t == p).mean()}
    for y, c in enumerate(CLASSES):
        called, true = p == y, t == y
        row[f"precision_{c}"] = (called & true).sum() / called.sum() if called.sum() else np.nan
        row[f"recall_{c}"] = (called & true).sum() / true.sum() if true.sum() else np.nan
    return row


def exact_mcnemar(n01, n10):
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = n01 + n10
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


OUT.mkdir(parents=True, exist_ok=True)
runs = {"Baseline (real only)": XVAL_BASELINE, "CPDA model": XVAL_CPDA}
preds = {name: pd.read_csv(run / "predictions.csv") for name, run in runs.items()}

# ---- Table 2: mean +- SD across folds (SD with ddof=1, as in the xval's metrics_summary.csv)
rows, cpda_rows = [], []
for name, p in preds.items():
    real = pd.DataFrame([fold_metrics(g) for _, g in p[p["photo_type"] == "real"].groupby("fold")])
    sup = p[p["photo_type"] == "super"].groupby("fold").apply(
        lambda g: (g["y_true"] == g["y_pred"]).mean(), include_groups=False)
    row = {"model": name, "n_real": int((p["photo_type"] == "real").sum()), "n_cpda": int((p["photo_type"] == "super").sum())}
    for col in real.columns:
        row[f"{col}_mean"], row[f"{col}_sd"] = real[col].mean(), real[col].std()
    row["cpda_classified_nonfeeding_mean"], row["cpda_classified_nonfeeding_sd"] = sup.mean(), sup.std()
    row["cpda_classified_nonfeeding_pooled"] = (p.loc[p["photo_type"] == "super", "y_true"]
                                                == p.loc[p["photo_type"] == "super", "y_pred"]).sum()
    rows.append(row)
    cpda_rows += [{"model": name, "fold": f, "share_classified_nonfeeding": v} for f, v in sup.items()]
table2 = pd.DataFrame(rows)
table2.to_csv(OUT / "table2_xval.csv", index=False)
pd.DataFrame(cpda_rows).to_csv(OUT / "cpda_images_per_fold.csv", index=False)

# Check against the xval's own summary file (catches a silent change in how folds are averaged)
for name, run in runs.items():
    s = pd.read_csv(run / "metrics_summary.csv", header=[0, 1], index_col=0)
    mine = table2.set_index("model").loc[name]
    assert abs(s.loc["real", ("accuracy", "mean")] - mine["accuracy_mean"]) < 1e-9, name
    assert abs(s.loc["super", ("accuracy", "mean")] - mine["cpda_classified_nonfeeding_mean"]) < 1e-9, name

# ---- McNemar on real photos, pooled out-of-fold predictions
a = preds["Baseline (real only)"]
b = preds["CPDA model"]
m = a.merge(b, on="filename", suffixes=("_base", "_cpda"), validate="one_to_one")
m = m[m["photo_type_base"] == "real"]
assert (m["y_true_base"] == m["y_true_cpda"]).all() and (m["fold_base"] == m["fold_cpda"]).all()
right_base = m["y_true_base"] == m["y_pred_base"]
right_cpda = m["y_true_cpda"] == m["y_pred_cpda"]
n01, n10 = int((right_base & ~right_cpda).sum()), int((~right_base & right_cpda).sum())
mcnemar = {"n_real_photos": len(m), "accuracy_baseline_pooled": right_base.mean(), "accuracy_cpda_pooled": right_cpda.mean(),
           "right_only_baseline": n01, "right_only_cpda": n10, "p_exact_two_sided": exact_mcnemar(n01, n10),
           "rule": "pre-set: p < 0.05; if not significant, keep the CPDA model"}
(OUT / "mcnemar_real_photos.json").write_text(json.dumps(mcnemar, indent=2))

# ---- Table 3: held-out test sets with Wilson intervals
tm = pd.read_csv(TEST_RUN / "metrics.csv")
t3 = []
for _, r in tm.iterrows():
    FF, FN, NF, NN = r.true_F_pred_F, r.true_F_pred_N, r.true_N_pred_F, r.true_N_pred_N
    row = {"test_set": r.test_set, "subset": r.subset, "n_F": int(r.n_F), "n_N": int(r.n_N)}
    for name, k, n in [("accuracy", FF + NN, r.n), ("precision_F", FF, FF + NF), ("recall_F", FF, FF + FN),
                       ("precision_N", NN, NN + FN), ("recall_N", NN, NN + NF)]:
        lo, hi = wilson(k, n)
        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = k / n if n else np.nan, lo, hi
    t3.append(row)
table3 = pd.DataFrame(t3)
table3.to_csv(OUT / "table3_test.csv", index=False)

# ---- Readable summary
f = lambda r, c: f"{r[c + '_mean']:.3f} ± {r[c + '_sd']:.3f}"
lines = ["# Feeding classifier: numbers for Results 3.1", "", "## Table 2 (five-fold cross-validation, mean ± SD across folds)", "",
         "| Model | Accuracy (real) | Feeding precision | Feeding recall | Non-feeding precision | Non-feeding recall | CPDA images classified as non-feeding |",
         "|---|---|---|---|---|---|---|"]
for _, r in table2.iterrows():
    lines.append(f"| {r.model} | {f(r,'accuracy')} | {f(r,'precision_F')} | {f(r,'recall_F')} | {f(r,'precision_N')} | "
                 f"{f(r,'recall_N')} | {f(r,'cpda_classified_nonfeeding')} ({int(r.cpda_classified_nonfeeding_pooled)}/{r.n_cpda}) |")
lines += ["", f"McNemar (real photos, n = {mcnemar['n_real_photos']:,}): right only for baseline {n01}, right only for CPDA {n10}, "
          f"exact two-sided p = {mcnemar['p_exact_two_sided']:.3f}", "", "## Table 3 (final CPDA model, 95% Wilson CI)", "",
          "| Test set | F / N | Accuracy | Feeding precision | Feeding recall | Non-feeding precision | Non-feeding recall |",
          "|---|---|---|---|---|---|---|"]
ci = lambda r, c: f"{r[c]:.3f} ({r[c + '_lo']:.3f}–{r[c + '_hi']:.3f})"
for _, r in table3.iterrows():
    lines.append(f"| {r.test_set} / {r.subset} | {r.n_F:,} / {r.n_N:,} | {ci(r,'accuracy')} | {ci(r,'precision_F')} | "
                 f"{ci(r,'recall_F')} | {ci(r,'precision_N')} | {ci(r,'recall_N')} |")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
(OUT / "run_info.json").write_text(json.dumps({
    "script": Path(__file__).name, "date": datetime.now().isoformat(timespec="seconds"),
    "python": platform.python_version(), "pandas": pd.__version__,
    "inputs": [str(p.relative_to(MODULE_DIR.parent)) for p in (XVAL_BASELINE, XVAL_CPDA, TEST_RUN)]}, indent=2))
print("\n".join(lines))
print(f"\nSaved to {OUT.relative_to(MODULE_DIR.parent)}")
