"""
Step 3 - assign students to a persona with the saved (frozen) model.

The model's scaler and K-Means were fitted on TRAIN students only. Here they are only
applied (predict), never refitted, so new students cannot influence the model.

Usage (from the project folder):
    python src/predict_segment.py --input data/splits/holdout_enrollments.csv
    python src/predict_segment.py --input my_new_students.csv --output outputs/my_predictions.csv

The input needs the same columns as the dataset (one row per student per course).
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import build_student_features  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Assign learner personas with the saved model")
    parser.add_argument("--input", required=True, help="enrollment-level CSV")
    parser.add_argument("--model", default=str(ROOT / "models" / "segment_model.joblib"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "predictions.csv"))
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise SystemExit("Model not found. Run Step 2 first: python src/learner_segmentation.py")

    model = joblib.load(args.model)
    students = build_student_features(pd.read_csv(args.input))
    clusters = model["pipeline"].predict(students[model["features"]])   # transform + predict only

    result = pd.DataFrame({
        "Student_ID": students.index,
        "cluster": clusters,
        "persona": pd.Series(clusters).map(model["persona_names"]).to_numpy(),
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(f"Assigned {len(result):,} students -> {args.output}")
    print(result["persona"].value_counts().to_string())


if __name__ == "__main__":
    main()
