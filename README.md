# EdTech Learner Segmentation

Groups the students of an online course company into behaviour-based **personas** with K-Means clustering (unsupervised learning). The project checks that the groups are reliable, tests them on unseen students, and suggests a business action for each persona.

## Dataset
`data/raw/learner_dataset.csv`: around 14k rows (one row per student per course), 3,221 students, 33 columns.
Column descriptions are in `docs/data_dictionary.csv`. The dataset is used as it is.

## Setup in VS Code (once)
1. Open the project folder in VS Code (**File → Open Folder**).
2. Open a terminal (**Terminal → New Terminal**). Run every command below in this terminal, from the project folder.
3. Create a virtual environment and install the packages (Python 3.9 or newer):

```bash
python -m venv .venv

# activate it
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
```

If VS Code asks which interpreter to use, choose the one inside `.venv`.

## Run the project step by step

### Step 1: Split the students into train and holdout
```bash
python src/split_data.py
```
Puts 80% of the students in a training set and 20% in a holdout set. The split is by student, so no student is in both.
Creates `data/splits/train_enrollments.csv` and `data/splits/holdout_enrollments.csv`.

### Step 2: Train the model and test it
```bash
python src/learner_segmentation.py
```
Trains the model on the training students, tests it on the holdout students and prints the results in the terminal. It saves:
- `models/segment_model.joblib` (the trained model)
- result tables in `outputs/`
- charts in `outputs/figures/` (open the PNG files in VS Code to view them)

### Step 3: Assign personas to unseen students
```bash
python src/predict_segment.py --input data/splits/holdout_enrollments.csv --output outputs/holdout_predictions.csv
```
This uses the saved model and does not retrain it.
To score another file with the same columns as the dataset:
```bash
python src/predict_segment.py --input your_file.csv --output outputs/your_predictions.csv
```

## What Step 2 does
1. Loads the training students and explores the data
2. Builds 14 behaviour features per student (`src/features.py`)
3. Chooses the number of clusters (K) with the elbow rule
4. Trains K-Means and checks that the clusters are stable across random seeds
5. Profiles and names the personas
6. Validates them with placement status, a column the model never uses
7. Business insights: persona size, revenue share and lead source
8. Saves the model
9. Tests the model on the holdout students
10. Final check against `evaluation/answer_key.csv`

## Results
| Check | Result |
|---|---|
| Number of clusters (elbow rule) | 6 |
| Silhouette / Davies-Bouldin | 0.25 / 1.46 |
| Stability across random seeds (ARI) | 0.997 |
| Saved model vs. a fresh clustering of the holdout students (ARI) | 0.88 |
| Match with the answer key (ARI, train / holdout) | 0.72 / 0.76 |

Other package versions may give slightly different numbers.

## Personas
| Persona | Behaviour | Suggested action |
|---|---|---|
| Achievers | highest engagement, quiz average ≈ 84, 45% placed | upsell the next course, referrals |
| Steady Learners | close to average; largest group and largest revenue share | reminders, badges, course bundles |
| Working Upskillers | most work experience, smallest discounts, short sessions | recorded/weekend batches, EMI and corporate plans |
| Strugglers | many doubts and long sessions, but quiz average ≈ 45 | doubt-clearing sessions, 1:1 mentors |
| Discount Hunters | ≈ 47% average discount, half their courses dropped | stop deeper discounts, start-to-unlock offers |
| Early Dropouts | ≈ 81% of courses dropped, most refunds | first-week onboarding, inactivity alerts |

## How data leakage is avoided
- Students are split by student, not by row.
- The scaler, K, K-Means and persona names use training students only.
- Holdout students are only scored with the saved model and never used for training.
- Outcome columns (placement, certificate, capstone score, rating, completion date, repeat purchase) are not used as features.
- The answer key is read only at the very end, after the model is saved.

## Project structure
```
learner-segmentation/
├── README.md
├── requirements.txt
├── data/raw/learner_dataset.csv
├── docs/data_dictionary.csv            # column descriptions
├── evaluation/answer_key.csv           # used only in the final check
└── src/
    ├── split_data.py                   # Step 1
    ├── learner_segmentation.py         # Step 2
    ├── predict_segment.py              # Step 3
    └── features.py                     # student features (used by Steps 2 and 3)
```
The steps create these folders: `data/splits/`, `models/` and `outputs/`.

## Troubleshooting
- **"No module named …"**: activate the virtual environment, then run `pip install -r requirements.txt`.
- **"Run Step 1 first"**: run `python src/split_data.py` before Step 2.
- **"Model not found"**: run Step 2 before Step 3.
- **"running scripts is disabled on this system" (Windows)** when activating: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in the terminal, then activate again.
- **`python` not found (macOS/Linux)**: use `python3`.
