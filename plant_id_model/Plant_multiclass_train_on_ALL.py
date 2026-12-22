# Plant ID multiclass model, trained on the whole dev pool
#
# Test it ONCE on the plant test sets (gold, mixed plants) with the test script.
#
# Run from the repo root:  python plant_id_model/Plant_multiclass_train_on_ALL.py

import os
import sys
import json
import random
import hashlib
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


###############################################################
# Settings (recipe values must match Plant_multiclass_xval.py)

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent  # image paths in dev_pool.csv are relative to the repo root
TRAINING_CSV = PROJECT_ROOT / "data" / "splits" / "plant" / "dev_pool.csv"   # all 5 folds
MODELS_DIR = MODULE_DIR / "models"
RESULTS_DIR = MODULE_DIR / "results"

USE_KINDS = ["composite", "plain"]   # same as xval run multiclass_xval_2026-10-20_1536
SEED_VALUE = 321
GENERATOR_SEED = 123
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 10            # same fixed number as the xval
LEARNING_RATE = 1e-5
DROPOUT_RATE = 0.5
DENSE_UNITS = 512
TRAINABLE_BLOCK = "conv5_block"

# Fixed class order (alphabetical), same as the xval: output 0 = Achillea, output 1 = Anaphalis, ...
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

# A NEW model file every time; existing models are never overwritten
MODEL_NAME = f"plant_multiclass_final_{'_and_'.join(USE_KINDS)}_{datetime.now():%Y-%m-%d}"
MODEL_OUTPUT = MODELS_DIR / f"{MODEL_NAME}.keras"
RUN_DIR = RESULTS_DIR / f"train_{MODEL_NAME}"   # run record: run_info.json, history.csv, log.txt


###############################################################
# Run folder and log

if MODEL_OUTPUT.exists():
    sys.exit(f"{MODEL_OUTPUT} already exists. Rename or move it first (models are never overwritten)")
MODELS_DIR.mkdir(exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=False)

os.chdir(PROJECT_ROOT)   # so the relative image paths in the CSV work


class Tee:
    """Send everything printed to the console AND to log.txt."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
    def flush(self):
        for stream in self.streams:
            stream.flush()
    def __getattr__(self, name):
        return getattr(self.streams[0], name)

sys.stdout = Tee(sys.__stdout__, open(RUN_DIR / "log.txt", "w"))
print(f"Run folder: {RUN_DIR}")
print(f"Model will be saved to: {MODEL_OUTPUT}")


###############################################################
# Load the data (same filter as the xval: only USE_KINDS)

train_df = pd.read_csv(TRAINING_CSV)
train_df = train_df[train_df["kind"].isin(USE_KINDS)].reset_index(drop=True)

print(f"Training on {len(train_df)} images (all folds)")
print(train_df.groupby(["label", "kind"]).size().unstack())


###############################################################
# Run record

def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()

run_info = {
    "script": Path(__file__).name,
    "started": datetime.now().isoformat(timespec="seconds"),
    "git_commit": git("rev-parse", "HEAD"),
    "git_uncommitted_changes": git("status", "--porcelain", "--untracked-files=no").splitlines(),
    "python": platform.python_version(),
    "tensorflow": tf.__version__,
    "machine": platform.platform(),
    "gpus": [gpu.name for gpu in tf.config.get_visible_devices("GPU")],
    "config": {"use_kinds": USE_KINDS, "seed": SEED_VALUE, "img_size": [IMG_HEIGHT, IMG_WIDTH],
               "batch_size": BATCH_SIZE, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
               "dropout": DROPOUT_RATE, "dense_units": DENSE_UNITS,
               "trainable_block": TRAINABLE_BLOCK, "species": SPECIES},
    "data": {"training_csv": str(TRAINING_CSV.relative_to(PROJECT_ROOT)),
             "training_csv_md5": md5(TRAINING_CSV),
             "n_images": len(train_df),
             "counts": {f"{label}_{kind}": int(n)
                        for (label, kind), n in train_df.groupby(["label", "kind"]).size().items()}},
    "model_file": str(MODEL_OUTPUT.relative_to(PROJECT_ROOT)),
}

def save_run_info():
    with open(RUN_DIR / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

save_run_info()

if not run_info["gpus"]:
    print("WARNING: no GPU visible, training on the CPU")
if run_info["git_uncommitted_changes"]:
    print(f"Note: uncommitted changes: {run_info['git_uncommitted_changes']}")


###############################################################
# Model (same as build_model() in the xval)

os.environ["PYTHONHASHSEED"] = str(SEED_VALUE)
random.seed(SEED_VALUE)
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)

base_model = ResNet50(include_top=False, weights="imagenet")
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(DROPOUT_RATE)(x)
x = Dense(DENSE_UNITS, activation="relu")(x)
x = Dropout(DROPOUT_RATE)(x)
outputs = Dense(len(SPECIES), activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=outputs)

# Freeze everything except the last block of ResNet50
for layer in base_model.layers:
    layer.trainable = TRAINABLE_BLOCK in layer.name

model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss="categorical_crossentropy",
              metrics=["accuracy"])


###############################################################
# Train (fixed EPOCHS, no validation, same augmentation as the xval training folds)

train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input,
                                   horizontal_flip=True,
                                   shear_range=0.2)

train_generator = train_datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="label",
    classes=SPECIES,               # fixed class order
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    seed=GENERATOR_SEED,
    shuffle=True,
)
# flow_from_dataframe silently skips images it can't find
assert train_generator.samples == len(train_df), "some training images were not found"
print("Class indices:", train_generator.class_indices)

history = model.fit(train_generator, epochs=EPOCHS, verbose=2)   # one line per epoch
pd.DataFrame(history.history).rename_axis("epoch").to_csv(RUN_DIR / "history.csv")


###############################################################
# Save the model + finish the run record

model.save(str(MODEL_OUTPUT))
run_info["model_md5"] = md5(MODEL_OUTPUT)
run_info["finished"] = datetime.now().isoformat(timespec="seconds")
save_run_info()
print(f"\nSaved model to {MODEL_OUTPUT}")
print(f"Run record in {RUN_DIR}")