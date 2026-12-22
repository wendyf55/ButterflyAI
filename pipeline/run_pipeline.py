"""run_pipeline.py: feeding model -> plant model on any list of photos.

Input:  a CSV with an `image_path` column (relative to the repo root, or absolute).
        Every other column (labels, location, butterfly species, ...) is copied to the output unchanged.
Output: pipeline/results/<name>_<date>_<time>/predictions.csv (one row per photo) + run_info.json

Per photo:
  feeding_score    feeding model output = P(non-feeding), same as the feeding test script
  feeding_call     "N" if feeding_score > FEEDING_THRESHOLD, else "F"
  score_<species>  the plant model's 10 scores (run on EVERY photo, feeding or not)
  plant_predicted, plant_top_score
  plant_answer     plant_predicted, or "unsure" if plant_top_score < CUTOFF
  final_label      "not_feeding" if feeding_call is "N", else plant_answer
  load_error       empty unless the image couldn't be opened (then no predictions for that row)

Both models get the same input as in their test scripts: 224x224, "nearest" resize, ResNet50 preprocessing.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array
assert tf.__version__ == "2.19.1", f"Run this in the butterflyai_gpu environment (TF 2.19.1), not TF {tf.__version__}"

###############################################################
# Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEEDING_MODEL = PROJECT_ROOT / "feeding_model" / "models" / "feeding_final_real_and_super_2026-10-01.keras"
PLANT_MODEL = PROJECT_ROOT / "plant_id_model" / "models" / "plant_multiclass_final_composite_and_plain_2026-10-27.keras"

FEEDING_THRESHOLD = 0.5   # same as training/testing: score > 0.5 -> non-feeding
CUTOFF = 0.952             # plant "unsure" cut-off. SET THIS before running
UNSURE = "unsure"
IMG_SIZE = (224, 224)
CHUNK = 256               # photos held in memory at once
BATCH_SIZE = 32

# Same fixed class order as the plant training scripts: output 0 = Achillea, output 1 = Anaphalis, ...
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
SCORE_COLUMNS = ["score_" + s for s in SPECIES]
OUTPUT_COLUMNS = ["load_error", "feeding_score", "feeding_call", *SCORE_COLUMNS,
                  "plant_predicted", "plant_top_score", "plant_answer", "final_label"]

###############################################################
# Helpers

def load_image(path):
    # Same as both test scripts: 224x224 with "nearest" resizing, aspect ratio not kept
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return img_to_array(load_img(path, target_size=IMG_SIZE, interpolation="nearest"))

def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()

###############################################################
# Input

parser = argparse.ArgumentParser(description="Feeding model -> plant model on a CSV of photos")
parser.add_argument("--input", required=True, help="CSV with an image_path column")
parser.add_argument("--name", required=True, help="short name for the run folder, e.g. gold")
parser.add_argument("--limit", type=int, help="only the first N photos (quick test)")
args = parser.parse_args()

assert CUTOFF is not None, "Set CUTOFF at the top of the script first"
input_csv = Path(args.input).resolve()
df = pd.read_csv(input_csv)
assert "image_path" in df.columns, f"{input_csv} has no image_path column"
clash = [c for c in OUTPUT_COLUMNS if c in df.columns]
assert not clash, f"input already has output column(s) {clash}; rename them first"
if args.limit:
    df = df.head(args.limit)
df = df.reset_index(drop=True)

run_dir = PROJECT_ROOT / "pipeline" / "results" / f"{args.name}_{datetime.now():%Y-%m-%d_%H%M}"
run_dir.mkdir(parents=True, exist_ok=False)   # never overwrite an earlier run
started = datetime.now().isoformat(timespec="seconds")
print(f"{len(df):,} photos from {input_csv.name} -> {run_dir.relative_to(PROJECT_ROOT)}")

###############################################################
# Predict: load each chunk of photos once, score with both models

feeding_model = tf.keras.models.load_model(FEEDING_MODEL, compile=False)
plant_model = tf.keras.models.load_model(PLANT_MODEL, compile=False)

feeding_scores = np.full(len(df), np.nan)
plant_scores = np.full((len(df), len(SPECIES)), np.nan)
errors = [""] * len(df)

for start in range(0, len(df), CHUNK):
    rows, images = [], []
    for i in range(start, min(start + CHUNK, len(df))):
        try:
            images.append(load_image(df.at[i, "image_path"]))
            rows.append(i)
        except Exception as e:   # missing or broken file: record it and keep going
            errors[i] = f"{type(e).__name__}: {e}"
    if images:
        x = preprocess_input(np.stack(images))
        feeding_scores[rows] = feeding_model.predict(x, batch_size=BATCH_SIZE, verbose=0).ravel()
        plant_scores[rows] = plant_model.predict(x, batch_size=BATCH_SIZE, verbose=0)
    print(f"  {min(start + CHUNK, len(df)):,}/{len(df):,} photos", flush=True)

###############################################################
# Calls and final label

ok = ~np.isnan(feeding_scores)
filled = np.nan_to_num(plant_scores)

out = df.copy()
out["load_error"] = errors
out["feeding_score"] = feeding_scores
out["feeding_call"] = np.where(~ok, "", np.where(feeding_scores > FEEDING_THRESHOLD, "N", "F"))
out[SCORE_COLUMNS] = plant_scores
out["plant_predicted"] = np.where(ok, np.array(SPECIES)[filled.argmax(axis=1)], "")
out["plant_top_score"] = np.where(ok, filled.max(axis=1), np.nan)
out["plant_answer"] = np.where(~ok, "", np.where(out["plant_top_score"] >= CUTOFF, out["plant_predicted"], UNSURE))
out["final_label"] = np.where(~ok, "", np.where(out["feeding_call"] == "N", "not_feeding", out["plant_answer"]))
out.to_csv(run_dir / "predictions.csv", index=False)

###############################################################
# Run record

run_info = {
    "script": Path(__file__).name,
    "started": started,
    "finished": datetime.now().isoformat(timespec="seconds"),
    "git_commit": git("rev-parse", "HEAD"),
    "git_uncommitted_changes": git("status", "--porcelain", "--untracked-files=no").splitlines(),
    "python": platform.python_version(),
    "tensorflow": tf.__version__,
    "machine": platform.platform(),
    "input_csv": str(input_csv.relative_to(PROJECT_ROOT)) if input_csv.is_relative_to(PROJECT_ROOT) else str(input_csv),
    "input_md5": md5(input_csv),
    "limit": args.limit,
    "n_photos": len(df),
    "n_load_errors": int((~ok).sum()),
    "feeding_model": str(FEEDING_MODEL.relative_to(PROJECT_ROOT)),
    "feeding_model_md5": md5(FEEDING_MODEL),
    "feeding_threshold": FEEDING_THRESHOLD,
    "feeding_score_meaning": "P(non-feeding); classes F=0, N=1",
    "plant_model": str(PLANT_MODEL.relative_to(PROJECT_ROOT)),
    "plant_model_md5": md5(PLANT_MODEL),
    "plant_species_order": SPECIES,
    "plant_cutoff": CUTOFF,
    "image_size": list(IMG_SIZE),
    "resize": "nearest",
}
(run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

print(f"\nLoad errors: {(~ok).sum()}")
print("Feeding calls:", out["feeding_call"].value_counts().to_dict())
print("Final labels:\n" + out["final_label"].value_counts().to_string())
print(f"\nSaved to {run_dir.relative_to(PROJECT_ROOT)}")