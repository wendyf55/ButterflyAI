"""make_pipeline_test_sets.py: build the two pipeline evaluation inputs.

Writes data/splits/pipeline/test_gold.csv and test_mixed_plants.csv: one row per photo with the
truth for BOTH steps (feeding_label, plant_label) plus iNat metadata, ready for run_pipeline.py.
  gold          2,162 photos, all on one of the 10 target plants (2,141 F / 21 N)
  mixed_plants    138 Block A photos with a plant ID (24 target, 114 other plants)
Truth comes from the existing splits (feeding: test1.csv; plant: test_gold / test_mixed_plants).

"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
OUT_DIR = SPLITS / "pipeline"

COLUMNS = ["image_path", "set", "feeding_label", "plant_label", "is_target", "plant_taxon_rank",
           "plant_scientific_name", "observation_id", "observed_on", "latitude", "longitude",
           "place_state_name", "place_guess", "coordinates_obscured", "positional_accuracy",
           "butterfly_species", "butterfly_common_name", "image_url"]

## feeding truth for every photo, from Feeding Test 1 (NF written as N, same as the model's classes)
test1 = pd.read_csv(SPLITS / "feeding" / "test1.csv")
test1["feeding_label"] = test1["label"].replace({"NF": "N"})
assert set(test1["feeding_label"]) == {"F", "N"}
feeding = test1.set_index("image_path")[["feeding_label", "image_url"]]

# gold set - plant truth from test_gold.csv, observation metadata from Joint gold standard
gold = pd.read_csv(SPLITS / "plant" / "test_gold.csv").rename(columns={"label": "plant_label"})
gold = gold.join(feeding, on="image_path")
assert gold["feeding_label"].notna().all(), "some gold photos are missing from test1.csv"

meta = pd.read_csv(ROOT / "data" / "metadata" / "joint_gold" / "Joint_gold_standard.csv", low_memory=False)
meta = meta.rename(columns={"id": "observation_id",
                            "scientific_name": "butterfly_species",
                            "common_name": "butterfly_common_name"})
gold["FileName"] = gold["image_path"].str.split("/").str[-1]
gold = gold.merge(meta[["FileName", "observation_id", "observed_on", "latitude", "longitude",
                        "place_state_name", "place_guess", "coordinates_obscured", "positional_accuracy",
                        "butterfly_species", "butterfly_common_name", "plant_scientific_name"]],
                  on="FileName", how="left", validate="one_to_one")
assert gold["observation_id"].notna().all(), "some gold photos have no metadata row"
assert (gold["plant_label"] == gold["plant_scientific_name"].str.replace(" ", "_")).all(), "plant labels disagree"
gold["set"] = "gold"
gold["is_target"] = True
gold["plant_taxon_rank"] = "species"

# Mixed plants: Block A photos with a plant ID (8 ambiguous IDs already excluded in make_splits.py)
mixed = pd.read_csv(SPLITS / "plant" / "test_mixed_plants.csv").rename(
    columns={"label": "plant_label", "taxon_rank": "plant_taxon_rank"})
mixed = mixed.join(feeding, on="image_path")
assert mixed["feeding_label"].notna().all(), "some mixed-plants photos are missing from test1.csv"
mixed["set"] = "mixed_plants"
mixed["place_state_name"] = "British Columbia"   # Block A = the BC rows of the BIMBY 2024 file

# Save and summarize
OUT_DIR.mkdir(parents=True, exist_ok=True)
for name, df in {"gold": gold, "mixed_plants": mixed}.items():
    df = df.reindex(columns=COLUMNS)
    df.to_csv(OUT_DIR / f"test_{name}.csv", index=False)
    print(f"\n{name}: {len(df):,} photos -> {(OUT_DIR / f'test_{name}.csv').relative_to(ROOT)}")
    print(pd.crosstab(df["feeding_label"], df["is_target"].map({True: "target plant", False: "other plant"}),
                      margins=True).to_string())