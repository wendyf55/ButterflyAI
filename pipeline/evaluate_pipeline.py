"""evaluate_pipeline.py: end-to-end metrics for pipeline runs on labelled test sets.

Needs the truth columns written by make_pipeline_test_sets.py: feeding_label (F/N), plant_label, is_target.
For each run folder given, writes into that folder:
  evaluation.md                 everything below, readable
  evaluation_setups.csv         one row per set-up (see below)
  evaluation_outcomes.csv       truth group x output, for every set-up
  evaluation_per_species.csv    full pipeline, feeding photos on each target plant

The right output for one photo:
  non-feeding photo (feeding_label N)        -> "not_feeding"
  feeding on one of the 10 target plants     -> that species
  feeding on another plant                   -> "unsure" (the model can't know that plant)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNSURE = "unsure"
NOT_FEEDING = "not_feeding"
GROUPS = ["feeding, target plant", "feeding, other plant", "non-feeding"]
OUTCOMES = ["right species", "wrong species", UNSURE, NOT_FEEDING]
RIGHT_OUTPUT = {"feeding, target plant": "right species", "feeding, other plant": UNSURE, "non-feeding": NOT_FEEDING}

def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion (Wilson score interval)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

def share(k, n):
    """'0.871 (1,883/2,162; 95% CI 0.856-0.885)'"""
    if n == 0:
        return "n/a (0 photos)"
    low, high = wilson(k, n)
    return f"{k / n:.3f} ({k:,}/{n:,}; 95% CI {low:.3f}-{high:.3f})"

def md_table(df):
    """Markdown table without extra packages."""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return [head, rule, *rows]

def evaluate(run_dir):
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "predictions.csv")
    run_info = json.loads((run_dir / "run_info.json").read_text())
    missing = {"feeding_label", "plant_label", "is_target"} - set(df.columns)
    if missing:
        sys.exit(f"{run_dir}: no truth columns {missing}; make the input with make_pipeline_test_sets.py")
    if (df["load_error"].fillna("") != "").any():
        sys.exit(f"{run_dir}: some photos failed to load; fix those first")

    is_target = df["is_target"].astype(bool)
    group = pd.Series(np.select([df["feeding_label"] == "N", is_target], ["non-feeding", "feeding, target plant"],
                                "feeding, other plant"), index=df.index)
    n_group = group.value_counts().reindex(GROUPS, fill_value=0)
    target_feeding = group == "feeding, target plant"

    setups = {
        "plant only, no cut-off": df["plant_predicted"],
        "plant only, cut-off": df["plant_answer"],
        "feeding filter, no cut-off": pd.Series(np.where(df["feeding_call"] == "N", NOT_FEEDING, df["plant_predicted"]),
                                                index=df.index),
        "full pipeline": df["final_label"],
    }

    lines = [f"# Pipeline evaluation: {run_dir.name}", "",
             f"Input: `{run_info['input_csv']}`, {len(df):,} photos. Plant cut-off {run_info['plant_cutoff']}, "
             f"feeding threshold {run_info['feeding_threshold']}.",
             f"Models: `{Path(run_info['feeding_model']).name}`, `{Path(run_info['plant_model']).name}`. "
             f"TensorFlow {run_info['tensorflow']}.", "",
             "Truth groups: " + ", ".join(f"{g} {n_group[g]:,}" for g in GROUPS) + ".", ""]

    # feeding step on its own
    f_true, f_call = df["feeding_label"], df["feeding_call"]
    lines += ["## Feeding step on its own", "",
              f"- Feeding photos called feeding (recall F): {share(((f_true == 'F') & (f_call == 'F')).sum(), (f_true == 'F').sum())}",
              f"- Non-feeding photos called non-feeding (recall N): {share(((f_true == 'N') & (f_call == 'N')).sum(), (f_true == 'N').sum())}",
              ""]

    #one row per set up
    setup_rows, outcome_rows = [], []
    for name, out in setups.items():
        is_species = ~out.isin([UNSURE, NOT_FEEDING])
        right = target_feeding & (out == df["plant_label"])
        outcome = pd.Series(np.select([out == NOT_FEEDING, out == UNSURE, right], [NOT_FEEDING, UNSURE, "right species"],
                                      "wrong species"), index=df.index)
        right_output = outcome == group.map(RIGHT_OUTPUT)
        setup_rows.append({
            "set-up": name,
            "species labels given": int(is_species.sum()),
            "right labels": int(right.sum()),
            "label precision": share(right.sum(), is_species.sum()),
            "target recall": share(right.sum(), target_feeding.sum()),
            "wrong species, target plant": int((target_feeding & is_species & ~right).sum()),
            "labels on other plants": int(((group == "feeding, other plant") & is_species).sum()),
            "labels on non-feeding photos": int(((group == "non-feeding") & is_species).sum()),
            "photos with the right output": share(right_output.sum(), len(df)),
        })
        table = pd.crosstab(group, outcome).reindex(index=GROUPS, columns=OUTCOMES, fill_value=0)
        for g in GROUPS:
            outcome_rows.append({"set-up": name, "truth": g, **table.loc[g].to_dict()})

    setups_df = pd.DataFrame(setup_rows)
    outcomes_df = pd.DataFrame(outcome_rows)
    setups_df.to_csv(run_dir / "evaluation_setups.csv", index=False)
    outcomes_df.to_csv(run_dir / "evaluation_outcomes.csv", index=False)

    lines += ["## Set-ups compared", "",
              "Only 'full pipeline' is the method; the others show what each step adds.", ""]
    lines += md_table(setups_df[["set-up", "species labels given", "right labels", "label precision", "target recall"]])
    lines += [""]
    lines += md_table(setups_df[["set-up", "wrong species, target plant", "labels on other plants",
                                 "labels on non-feeding photos", "photos with the right output"]])

    lines += ["", "## Full pipeline: what happened to each photo", "",
              "Right output: feeding on a target plant -> right species; feeding on another plant -> unsure; "
              "non-feeding -> not_feeding.", ""]
    full = outcomes_df[outcomes_df["set-up"] == "full pipeline"].drop(columns="set-up").copy()
    for col in OUTCOMES:   # "12 (5.6%)"
        full[col] = [f"{v} ({v / n_group[g]:.1%})" if n_group[g] else str(v) for v, g in zip(full[col], full["truth"])]
    lines += md_table(full)

    # per species full pipeline feeding photos on target plants
    if target_feeding.any():
        out = setups["full pipeline"]
        rows = []
        for species, part in df[target_feeding].groupby("plant_label"):
            o = out[part.index]
            n = len(part)
            rows.append({"species": species, "feeding photos": n,
                         "right species": f"{(o == species).mean():.3f}",
                         "lost at feeding step": f"{(o == NOT_FEEDING).mean():.3f}",
                         "unsure": f"{(o == UNSURE).mean():.3f}",
                         "wrong species": f"{(~o.isin([species, UNSURE, NOT_FEEDING])).mean():.3f}",
                         "labels given for this species": int((out == species).sum()),
                         "of which right": int(((out == species) & target_feeding & (df["plant_label"] == species)).sum())})
        per_species = pd.DataFrame(rows).sort_values("right species")
        per_species.to_csv(run_dir / "evaluation_per_species.csv", index=False)
        lines += ["", "## Full pipeline per target species (feeding photos only)", "",
                  "Shares are of that species' feeding photos. The last two columns count every photo labelled "
                  "with that species, including non-feeding photos.", ""]
        lines += md_table(per_species)

    text = "\n".join(lines) + "\n"
    (run_dir / "evaluation.md").write_text(text)
    print(text)
    print(f"Saved to {run_dir}/evaluation.md\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for folder in sys.argv[1:]:
        evaluate(folder)
