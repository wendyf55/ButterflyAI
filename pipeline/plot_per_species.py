"""plot_per_species.py: Figure for Results 3.3, what the pipeline did with the feeding photographs on
each target plant in the gold standard.

One horizontal bar per plant species, split into: right species / 'unsure' / lost at the feeding step /
wrong species (shares of that species' feeding photographs). Recomputed from the run's predictions.csv,
with the same rules as evaluate_pipeline.py.

Writes into the run folder: per_species_outcomes.csv, per_species_outcomes.png / .pdf

Run from the repo root (pandas + matplotlib, no TensorFlow):
  python pipeline/plot_per_species.py pipeline/results/gold_2026-12-02_1359
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUTCOMES = ["right species", "unsure", "lost at feeding step", "wrong species"]
# default categorical slots 1-4 in fixed order (validated palette); text stays in the text inks
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2 = "#191919", "#666666"

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
df = pd.read_csv(run_dir / "predictions.csv")
feeding = df[(df["feeding_label"] == "F") & df["is_target"].astype(bool)].copy()
out = feeding["final_label"]
feeding["outcome"] = "wrong species"
feeding.loc[out == feeding["plant_label"], "outcome"] = "right species"
feeding.loc[out == "unsure", "outcome"] = "unsure"
feeding.loc[out == "not_feeding", "outcome"] = "lost at feeding step"

counts = pd.crosstab(feeding["plant_label"], feeding["outcome"]).reindex(columns=OUTCOMES, fill_value=0)
shares = counts.div(counts.sum(axis=1), axis=0)
table = counts.add_prefix("n_").join(shares.add_prefix("share_"))
table.insert(0, "feeding_photos", counts.sum(axis=1))
table = table.sort_values("share_right species")
table.to_csv(run_dir / "per_species_outcomes.csv")

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(6.5, 4.0))
y = range(len(table))
left = pd.Series(0.0, index=table.index)
for outcome, colour in zip(OUTCOMES, COLOURS):
    width = table[f"share_{outcome}"]
    ax.barh(list(y), width, left=left, color=colour, edgecolor="white", linewidth=1.5, height=0.72, label=outcome)
    left += width
# selective direct label: the share with the right species, inside the first segment
for i, (_, r) in enumerate(table.iterrows()):
    ax.text(0.015, i, f"{r['share_right species']:.0%}", va="center", ha="left", color="white", fontsize=8, fontweight="bold")
labels = [f"$\\it{{{s.split('_')[0]}\\ {s.split('_')[1]}}}$ (n = {n})" for s, n in zip(table.index, table["feeding_photos"])]
ax.set_yticks(list(y), labels)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of feeding photographs on that plant (gold standard)")
ax.tick_params(axis="y", length=0)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
handles, names = ax.get_legend_handles_labels()
fig.legend(handles, names, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=8.5,
           handlelength=1.2, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(run_dir / "per_species_outcomes.png", dpi=300)
fig.savefig(run_dir / "per_species_outcomes.pdf")
print(table.round(3).to_string())
print(f"\nSaved to {run_dir}/per_species_outcomes.png")
