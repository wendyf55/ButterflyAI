# test_plant_final_model.py
#
# Tests the final plant multiclass model ONCE on the plant test sets, with and without an "unsure" answer.
#
# "Unsure" rule: if the model's top score is below CUTOFF, the answer is "unsure" instead of a species.
# CUTOFF was fixed BEFORE this test (2026-10-27) from the xval run multiclass_xval_2026-10-20_1536:
# the lowest top score that gives >= 97% accuracy on the plain photos the model keeps
# (exact value 0.9515; kept 70.1% of plain photos). Nothing in this script is chosen on the test sets.
#
# Test sets:
#   - gold:          2,162 real butterfly-on-flower photos, every one is one of the 10 species
#  -> what "unsure" costs (correct answers lost) and gains (wrong labels avoided)
#   - mixed_plants:138 real photos, 24 are one of the 10 species, 114 are other plants
#                    -> for the 114 other plants "unsure" is the right answer
#   - sanity:20 composites per species from the dev pool. The final model trained on these,
#                    so it should score close to 100%. If not, label order or preprocessing is wrong.
#
# Run from the repo root:  python plant_id_model/test_plant_final_model.py

import json
import hashlib
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")   # save figures to file, no window
from matplotlib import pyplot as plt
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array


###############################################################
# Settings

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent   # image paths in the split CSVs are relative to the repo root
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "plant"
MODEL_FILE = MODULE_DIR / "models" / "plant_multiclass_final_composite_and_plain_2026-10-27.keras"
RESULTS_DIR = MODULE_DIR / "results" / f"test_{MODEL_FILE.stem}"

CUTOFF = 0.952         # frozen before testing (see top of file). Do not change after looking at results
UNSURE = "unsure"
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
SANITY_PER_SPECIES = 20
SEED = 321

# Same fixed class order as the training scripts: output 0 = Achillea, output 1 = Anaphalis, ...
SPECIES = [
    "Achillea_millefolium",
    "Anaphalis_margaritacea",
    "Apocynum_androsaemifolium",
    "Asclepias_speciosa",
    "Cirsium_arvense",
    "Ericameria_nauseosa",
    "Leucanthemum_vulgare",
    "Medicago_sativa",
    "Sisymbrium_loeselii",
    "Tripleurospermum_inodorum",
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)   # never overwrite an earlier test


###############################################################
# Helper functions

def load_images(image_paths):
    # "nearest" resizing matches training (ImageDataGenerator's default)
    images = []
    for path in image_paths:
        img = load_img(PROJECT_ROOT / path, target_size=(IMG_HEIGHT, IMG_WIDTH), interpolation="nearest")
        images.append(img_to_array(img).astype(np.uint8))   # uint8 keeps memory use low
    return np.array(images)


def predict(model, images):
    # Same ResNet50 preprocessing as training, in batches
    all_scores = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = preprocess_input(images[start:start + BATCH_SIZE].astype(np.float32))
        all_scores.append(model.predict(batch, verbose=0))
    return np.concatenate(all_scores)


def wilson(successes, n):
    # 95% confidence interval for a proportion (Wilson score interval); works for small n and 0 or n
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def share(mask):
    # "0.871 (1,883/2,162; 95% CI 0.856-0.885)"
    mask = np.asarray(mask, dtype=bool)
    k, n = int(mask.sum()), len(mask)
    low, high = wilson(k, n)
    return f"{k / n:.3f} ({k:,}/{n:,}; 95% CI {low:.3f}-{high:.3f})" if n else "n/a (0 photos)"


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()


###############################################################
# 1. Load the test sets and score them (one pass, scores saved)

gold = pd.read_csv(SPLITS_DIR / "test_gold.csv")
mixed = pd.read_csv(SPLITS_DIR / "test_mixed_plants.csv")
dev_pool = pd.read_csv(SPLITS_DIR / "dev_pool.csv")
sanity = (dev_pool[dev_pool["kind"] == "composite"]
          .groupby("label").sample(SANITY_PER_SPECIES, random_state=SEED).reset_index(drop=True))

test_sets = {"gold": gold, "mixed_plants": mixed, "sanity": sanity}
score_columns = ["score_" + s for s in SPECIES]

model = load_model(MODEL_FILE, compile=False)
for name, df in test_sets.items():
    print(f"Scoring {name} ({len(df)} images)...")
    scores = predict(model, load_images(df["image_path"]))     # shape (n_photos, 10)
    df[score_columns] = scores
    df["predicted"] = [SPECIES[i] for i in scores.argmax(axis=1)]   # forced choice, no "unsure"
    df["top_score"] = scores.max(axis=1)
    df["answer"] = np.where(df["top_score"] >= CUTOFF, df["predicted"], UNSURE)   # with "unsure"
    df.to_csv(RESULTS_DIR / f"predictions_{name}.csv", index=False)


###############################################################
# 2. Metrics. Every line goes into metrics.md

lines = [f"# Final plant model, tested once: {MODEL_FILE.name}", "",
         f"'Unsure' cut-off: {CUTOFF} (fixed before testing from xval multiclass_xval_2026-10-20_1536: "
         "lowest top score giving >= 97% accuracy on kept plain photos).", ""]

sanity_acc = (sanity["label"] == sanity["predicted"]).mean()
lines += [f"Sanity check (composites the model trained on, should be close to 1): accuracy {sanity_acc:.3f}", ""]

# ---- Gold: every photo is one of the 10 species
right = gold["predicted"] == gold["label"]
kept = gold["answer"] != UNSURE

lines += [f"## Gold ({len(gold):,} real photos, all one of the 10 species)", "",
          "| | without 'unsure' | with 'unsure' |",
          "|---|---|---|",
          f"| photos given a species | 1.000 | {share(kept)} |",
          f"| accuracy on photos given a species | {share(right)} | {share(right[kept])} |",
          f"| **wrong species given** (share of all photos) | {share(~right)} | {share(kept & ~right)} |",
          f"| right species given (share of all photos) | {share(right)} | {share(kept & right)} |",
          f"| 'unsure' (share of all photos) | 0 | {share(~kept)} |",
          ""]

# Per species. Precision = of the photos given this species, share that really are it
lines += ["Per species. Recall = share of that species' photos given the right species (without 'unsure').",
          "'Kept' and 'accuracy on kept' are with 'unsure'.", "",
          "| species | n | precision | recall | F1 | kept | accuracy on kept | precision on kept |",
          "|---|---|---|---|---|---|---|---|"]
precisions, recalls, f1s = [], [], []
for species in SPECIES:
    is_species = gold["label"] == species
    called = gold["predicted"] == species
    called_kept = gold["answer"] == species
    precision = (is_species & called).sum() / called.sum() if called.sum() else float("nan")
    recall = (is_species & called).sum() / is_species.sum()
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    precision_kept = (is_species & called_kept).sum() / called_kept.sum() if called_kept.sum() else float("nan")
    precisions.append(precision); recalls.append(recall); f1s.append(f1)
    species_kept = kept[is_species]
    acc_kept = right[is_species & kept].mean() if species_kept.sum() else float("nan")
    lines.append(f"| {species} | {is_species.sum()} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
                 f"{species_kept.mean():.3f} | {acc_kept:.3f} | {precision_kept:.3f} |")
lines += ["", f"Macro (average over species), without 'unsure': precision {np.nanmean(precisions):.3f}, "
          f"recall {np.mean(recalls):.3f}, F1 {np.mean(f1s):.3f}", ""]

# ---- Mixed plants: 24 target-species photos, 114 other plants
target = mixed[mixed["is_target"] == True]
other = mixed[mixed["is_target"] == False]

lines += [f"## Mixed plants ({len(target)} of the 10 species, {len(other)} other plants)", "",
          "For an other plant, the right answer is 'unsure'. Without 'unsure' every other plant gets a wrong species.", "",
          "| | without 'unsure' | with 'unsure' |",
          "|---|---|---|",
          f"| other plants called 'unsure' (correct) | 0 | {share(other['answer'] == UNSURE)} |",
          f"| other plants given one of the 10 species (wrong) | 1.000 | {share(other['answer'] != UNSURE)} |",
          f"| target photos given the right species | {share(target['predicted'] == target['label'])} | {share(target['answer'] == target['label'])} |",
          f"| target photos given a wrong species | {share(target['predicted'] != target['label'])} | {share((target['answer'] != target['label']) & (target['answer'] != UNSURE))} |",
          f"| target photos called 'unsure' | 0 | {share(target['answer'] == UNSURE)} |",
          "",
          f"Top score, median: target photos {target['top_score'].median():.3f}, other plants {other['top_score'].median():.3f}", ""]
lines.append("Species given to other plants that got past the cut-off:")
for species, count in other.loc[other["answer"] != UNSURE, "answer"].value_counts().items():
    lines.append(f"- {species}: {count}")
lines.append("")

(RESULTS_DIR / "metrics.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))


###############################################################
# 3. Confusion matrices with "unsure" as an 11th column (rows = truth, columns = answer)

columns = SPECIES + [UNSURE]
pd.crosstab(gold["label"], gold["answer"]).reindex(index=SPECIES, columns=columns, fill_value=0) \
    .to_csv(RESULTS_DIR / "confusion_gold_with_unsure.csv")
mixed_truth = np.where(mixed["is_target"] == True, mixed["label"], "other_plant")
pd.crosstab(pd.Series(mixed_truth, name="label"), mixed["answer"]) \
    .reindex(index=SPECIES + ["other_plant"], columns=columns, fill_value=0) \
    .to_csv(RESULTS_DIR / "confusion_mixed_plants_with_unsure.csv")


###############################################################
# 4. Cut-off curve: what every cut-off would have given (for the figure, NOT for choosing the cut-off)

curve = []
for c in np.round(np.arange(0, 1.0001, 0.01), 2):
    g_kept = gold["top_score"] >= c
    curve.append({
        "cutoff": c,
        "gold_kept": g_kept.mean(),
        "gold_accuracy_on_kept": right[g_kept].mean() if g_kept.any() else np.nan,
        "gold_wrong_species": (g_kept & ~right).mean(),
        "other_plants_unsure": (other["top_score"] < c).mean(),
        "target_right_species": ((target["top_score"] >= c) & (target["predicted"] == target["label"])).mean(),
    })
curve = pd.DataFrame(curve)
curve.to_csv(RESULTS_DIR / "cutoff_curve.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(curve["cutoff"], curve["gold_accuracy_on_kept"], label="Gold: accuracy on photos given a species")
ax.plot(curve["cutoff"], curve["gold_kept"], label="Gold: photos given a species")
ax.plot(curve["cutoff"], curve["gold_wrong_species"], label="Gold: wrong species given")
ax.plot(curve["cutoff"], curve["other_plants_unsure"], label="Other plants: called 'unsure' (correct)")
ax.axvline(CUTOFF, color="grey", linestyle="--", linewidth=1)
ax.text(CUTOFF, 0.02, f" cut-off {CUTOFF}", color="grey", ha="right", rotation=90, va="bottom")
ax.set_xlabel("Cut-off on the model's top score")
ax.set_ylabel("Share of photos")
ax.set_ylim(0, 1.02)
ax.set_xlim(0, 1)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)   # below the plot
fig.tight_layout()
fig.savefig(RESULTS_DIR / "cutoff_curve.png", dpi=200)


###############################################################
# 5. Run record

run_info = {
    "script": Path(__file__).name,
    "date": datetime.now().isoformat(timespec="seconds"),
    "git_commit": git("rev-parse", "HEAD"),
    "git_uncommitted_changes": git("status", "--porcelain", "--untracked-files=no").splitlines(),
    "python": platform.python_version(),
    "tensorflow": tf.__version__,
    "model_file": str(MODEL_FILE.relative_to(PROJECT_ROOT)),
    "model_md5": md5(MODEL_FILE),
    "cutoff": CUTOFF,
    "cutoff_source": "multiclass_xval_2026-10-20_1536, plain photos, lowest top score with >= 97% accuracy on kept",
    "image_size": [IMG_HEIGHT, IMG_WIDTH],
    "resize": "nearest",
    "test_csvs_md5": {name: md5(SPLITS_DIR / f"test_{name}.csv") for name in ["gold", "mixed_plants"]},
    "n_images": {name: len(df) for name, df in test_sets.items()},
}
with open(RESULTS_DIR / "run_info.json", "w") as f:
    json.dump(run_info, f, indent=2)

print(f"\nSaved to {RESULTS_DIR}")