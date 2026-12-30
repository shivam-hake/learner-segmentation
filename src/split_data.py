"""
Step 1 - split STUDENTS (not rows) into train (80%) and holdout (20%).

Why by student: one student has several rows (one per course). A row-level split would
put the same student in both sets, and the holdout would no longer be "unseen".

Step 2 fits everything on train only. The holdout plays the role of new students:
it is scored with the frozen model at the end.

Usage (from the project folder):  python src/split_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "learner_dataset.csv"
SPLITS = ROOT / "data" / "splits"
HOLDOUT_SHARE = 0.20
SEED = 42

if not RAW.exists():
    raise SystemExit("Dataset not found: expected data/raw/learner_dataset.csv")

df = pd.read_csv(RAW)
students = np.sort(df["Student_ID"].unique())
rng = np.random.default_rng(SEED)
holdout_ids = rng.choice(students, size=round(HOLDOUT_SHARE * len(students)), replace=False)

is_holdout = df["Student_ID"].isin(holdout_ids)
train, holdout = df[~is_holdout], df[is_holdout]

# safety checks: no student in both sets, nothing lost
assert set(train["Student_ID"]).isdisjoint(holdout["Student_ID"])
assert len(train) + len(holdout) == len(df)

SPLITS.mkdir(parents=True, exist_ok=True)
train.to_csv(SPLITS / "train_enrollments.csv", index=False)
holdout.to_csv(SPLITS / "holdout_enrollments.csv", index=False)

print(f"train:   {train['Student_ID'].nunique():,} students, {len(train):,} rows -> data/splits/train_enrollments.csv")
print(f"holdout: {holdout['Student_ID'].nunique():,} students, {len(holdout):,} rows -> data/splits/holdout_enrollments.csv")
print("No student appears in both sets.")
