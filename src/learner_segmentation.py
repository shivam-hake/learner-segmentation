"""
Step 2 - train the K-Means persona model on the training students, validate it,
and test it on the unseen holdout students.

Usage (from the project folder, after Step 1):
    python src/learner_segmentation.py

Results are printed in the terminal. It also saves:
    models/segment_model.joblib     the trained model (used by Step 3)
    outputs/*.csv                   result tables
    outputs/figures/*.png           charts
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import FEATURES, build_student_features  # noqa: E402  (same code Step 3 uses)

SPLITS, EVAL = ROOT / "data" / "splits", ROOT / "evaluation"
OUT, FIG, MODELS = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "models"
SEED = 42

BLUE, ORANGE, AQUA, YELLOW, RED, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, GREY, RED])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#84b9f3", "#1757ac"])
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "font.size": 9.5,
})
pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)

# Each persona's "signature": features that should stand out (+ high, - low).
SIGNATURES = {
    "Achievers":          {"completion_rate": 1, "avg_quiz_score": 1, "avg_live_sessions": 1, "avg_progress_pct": 1},
    "Steady Learners":    None,   # closest to the overall average
    "Working Upskillers": {"years_of_experience": 2, "avg_discount_pct": -1},
    "Strugglers":         {"avg_doubts": 1, "avg_quiz_score": -1},
    "Discount Hunters":   {"avg_discount_pct": 1, "avg_progress_pct": -1, "n_courses": 0.5},
    "Early Dropouts":     {"refund_rate": 1, "dropout_rate": 1, "avg_days_since_login": 1},
}
PLACE_ORDER = ["Placed", "Interviewing", "Not placed", "Not looking"]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 1. load
section("1. Load the training students")
if not (SPLITS / "train_enrollments.csv").exists():
    raise SystemExit("Run Step 1 first: python src/split_data.py")
for p in (OUT, FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SPLITS / "train_enrollments.csv", parse_dates=["Enrollment_Date", "Completion_Date"])
print(f"TRAIN: {df.shape[0]:,} rows x {df.shape[1]} columns | {df['Student_ID'].nunique():,} students")

# ---------------------------------------------------------------- 2. explore
section("2. Explore the data (training students only)")
reasons = {
    "Completion_Date": "course not completed (in progress or dropped)",
    "Capstone_Score": "capstone not reached (progress below 85%)",
    "Course_Rating": "student didn't rate the course",
    "Quiz_Avg_Score": "no quiz taken (progress below 5%)",
}
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("Missing values (each has a reason, so they are not errors):")
print(pd.DataFrame({"missing": missing, "% of rows": (missing / len(df) * 100).round(1),
                    "why": [reasons.get(c, "") for c in missing.index]}).to_string())

print("\nCourses per student:")
print(df.groupby("Student_ID").size().value_counts().sort_index().rename("students").to_string())
print("\nEnrollments by status:")
print(df["Completion_Status"].value_counts().to_string())

status_order = ["Completed", "In progress", "Dropped"]
by_course = (pd.crosstab(df["Course"], df["Completion_Status"], normalize="index") * 100)[status_order]
by_course = by_course.sort_values("Completed")
fig, ax = plt.subplots(figsize=(9, 3.4))
left = np.zeros(len(by_course))
for status, color in zip(status_order, [BLUE, ORANGE, AQUA]):
    vals = by_course[status].to_numpy()
    ax.barh(by_course.index, vals, left=left, color=color, edgecolor="white", linewidth=2, label=status)
    for i, v in enumerate(vals):
        ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                color="white" if color == BLUE else "#191919")
    left += vals
ax.set_xlim(0, 100); ax.grid(False); ax.set_xlabel("% of enrollments")
ax.set_title("Completion status by course (training students)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
plt.tight_layout(); save(fig, "01_completion_by_course")

# ---------------------------------------------------------------- 3. features
section("3. Build 14 behaviour features per student")
students = build_student_features(df)
X = students[FEATURES]
print(f"{students.shape[0]:,} students x {students.shape[1]} features")
print(X.describe().T[["mean", "std", "min", "max"]].to_string())

corr = X.corr()
fig, ax = plt.subplots(figsize=(9.5, 7.5))
im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=8)
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{corr.iat[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="#191919")
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="correlation")
ax.set_title("Feature correlations (training students)")
plt.tight_layout(); save(fig, "02_feature_correlation")

# ---------------------------------------------------------------- 4. choose K
section("4. Choose the number of clusters (K)")
print("Rule: the elbow is the last K before the gain from one more cluster drops by more than half.")
X_scaled = StandardScaler().fit_transform(X)   # fitted on training students only
ks = list(range(2, 11))
rows = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_scaled)
    rows.append({"K": k, "inertia": km.inertia_,
                 "silhouette": silhouette_score(X_scaled, km.labels_),
                 "davies_bouldin": davies_bouldin_score(X_scaled, km.labels_)})
k_table = pd.DataFrame(rows).set_index("K")
k_table["gain_vs_K-1"] = -k_table["inertia"].diff()
k_table["gain_ratio"] = k_table["gain_vs_K-1"] / k_table["gain_vs_K-1"].shift(1)
halved = k_table.index[k_table["gain_ratio"] < 0.5]
K = int(halved[0]) - 1 if len(halved) else int(k_table["silhouette"].idxmax())
print(k_table.round(3).to_string())
print(f"\nElbow rule -> K = {K}")
k_table.to_csv(OUT / "k_selection.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, col, title in zip(axes, ["inertia", "silhouette", "davies_bouldin"],
                          ["Elbow: inertia", "Silhouette (higher = better)", "Davies-Bouldin (lower = better)"]):
    ax.plot(ks, k_table[col], color=BLUE, lw=2, marker="o", ms=6)
    ax.axvline(K, color="#999999", lw=1, ls="--")
    ax.set(title=title, xlabel="K (number of clusters)"); ax.set_xticks(ks)
plt.tight_layout(); save(fig, "03_choose_k")

# ---------------------------------------------------------------- 5. train + stability
section("5. Train K-Means and check stability")
pipe = Pipeline([("scale", StandardScaler()),
                 ("kmeans", KMeans(n_clusters=K, n_init=10, random_state=SEED))])
students["cluster"] = pipe.fit_predict(X)
Xs = pipe.named_steps["scale"].transform(X)
print(f"Silhouette:     {silhouette_score(Xs, students['cluster']):.3f}")
print(f"Davies-Bouldin: {davies_bouldin_score(Xs, students['cluster']):.3f}")
aris = [adjusted_rand_score(students["cluster"], KMeans(n_clusters=K, n_init=10, random_state=s).fit_predict(Xs))
        for s in [1, 2, 3, 4, 5]]
print(f"Stability ARI across 5 other seeds: {np.round(aris, 3)} -> mean {np.mean(aris):.3f}")

# ---------------------------------------------------------------- 6. profile + name
section("6. Profile and name the personas")
z_profile = pd.DataFrame(Xs, columns=FEATURES, index=students.index).groupby(students["cluster"]).mean()
for c in z_profile.index:
    row = z_profile.loc[c].sort_values()
    high = ", ".join(f"{f} ({v:+.1f})" for f, v in row[::-1].items() if v >= 0.5) or "-"
    low = ", ".join(f"{f} ({v:+.1f})" for f, v in row.items() if v <= -0.5) or "-"
    print(f"Cluster {c} ({(students['cluster'] == c).sum()} students)\n   HIGH: {high}\n   LOW:  {low}")


def signature_score(z_row, sig):
    return -3 * z_row.abs().mean() if sig is None else sum(w * z_row[f] for f, w in sig.items())


# Hungarian algorithm: give each cluster its best unique persona name
if K == len(SIGNATURES):
    score = np.array([[signature_score(z_profile.loc[c], sig) for sig in SIGNATURES.values()]
                      for c in z_profile.index])
    r, c = linear_sum_assignment(-score)
    persona_names = {int(z_profile.index[i]): list(SIGNATURES)[j] for i, j in zip(r, c)}
else:
    persona_names = {int(c): f"Cluster {c}" for c in z_profile.index}   # name these yourself

students["persona"] = students["cluster"].map(persona_names)
PERSONA_ORDER = [p for p in SIGNATURES if p in persona_names.values()] or sorted(persona_names.values())
print("\nNames:", ", ".join(f"cluster {k} = {v}" for k, v in sorted(persona_names.items())))

profile = students.groupby("persona")[FEATURES].mean().loc[PERSONA_ORDER]
profile.insert(0, "students", students["persona"].value_counts())
print("\nAverage feature values per persona:")
print(profile.round(2).T.to_string())

z_named = z_profile.rename(index=persona_names).loc[PERSONA_ORDER]
fig, ax = plt.subplots(figsize=(12, 4.2))
im = ax.imshow(z_named.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5), aspect="auto")
ax.set_xticks(range(len(FEATURES)), [f.replace("_", "\n") for f in FEATURES], fontsize=7.5)
ax.set_yticks(range(len(z_named)), z_named.index)
for i in range(z_named.shape[0]):
    for j in range(z_named.shape[1]):
        ax.text(j, i, f"{z_named.iat[i, j]:+.1f}", ha="center", va="center", fontsize=7.5, color="#191919")
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="std. dev. from average\n(blue = below, red = above)")
ax.set_title("Persona profiles (training students)")
plt.tight_layout(); save(fig, "04_persona_profiles")

print(f"\nCheck: what would K = {K - 1} merge?")
smaller = KMeans(n_clusters=K - 1, n_init=10, random_state=SEED).fit_predict(Xs)
merge = pd.crosstab(students["persona"], smaller, normalize="columns").loc[PERSONA_ORDER] * 100
for col in merge.columns:
    parts = merge[col][merge[col] >= 20].sort_values(ascending=False)
    print(f"  K={K - 1} cluster {col}: " + " + ".join(f"{p} ({v:.0f}%)" for p, v in parts.items()))

# ---------------------------------------------------------------- 7. validate
section("7. Validate with placement status (not used for clustering)")
student_info = df.groupby("Student_ID").agg(
    placement=("Placement_Status", "first"),
    lead_source=("Lead_Source", "first"),
    education=("Highest_Education", "first"),
)
students = students.join(student_info)
placement = (pd.crosstab(students["persona"], students["placement"], normalize="index") * 100)
placement = placement.reindex(index=PERSONA_ORDER, columns=PLACE_ORDER).fillna(0)
print("% of students in each placement status:")
print(placement.round(1).to_string())

fig, ax = plt.subplots(figsize=(10, 3.8))
left = np.zeros(len(placement))
for res, color in zip(PLACE_ORDER, [BLUE, ORANGE, AQUA, YELLOW]):
    vals = placement[res].to_numpy()
    ax.barh(placement.index, vals, left=left, color=color, edgecolor="white", linewidth=2, label=res)
    for i, v in enumerate(vals):
        if v >= 8:
            ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if color == BLUE else "#191919")
    left += vals
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.grid(False); ax.set_xlabel("% of students")
ax.set_title("Placement status by persona (not used for clustering)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
plt.tight_layout(); save(fig, "05_placement_validation")

pca = PCA(n_components=2, random_state=SEED)
pts = pca.fit_transform(Xs)
print(f"\n2D view: the 2 PCA components keep {pca.explained_variance_ratio_.sum():.0%} of the variation")
ncols = 3
nrows = int(np.ceil(len(PERSONA_ORDER) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), sharex=True, sharey=True)
for ax, persona in zip(np.atleast_1d(axes).flat, PERSONA_ORDER):
    mask = (students["persona"] == persona).to_numpy()
    ax.scatter(pts[~mask, 0], pts[~mask, 1], s=5, color="#dcdcdc", linewidths=0)
    ax.scatter(pts[mask, 0], pts[mask, 1], s=7, color=BLUE, alpha=0.6, linewidths=0)
    ax.set_title(f"{persona} (n={mask.sum()})", fontsize=10)
for ax in list(np.atleast_1d(axes).flat)[len(PERSONA_ORDER):]:
    ax.axis("off")
fig.supxlabel("PCA component 1"); fig.supylabel("PCA component 2")
plt.tight_layout(); save(fig, "06_pca_personas")

gmm = GaussianMixture(n_components=K, random_state=SEED, n_init=3).fit(Xs)
print(f"K-Means vs Gaussian Mixture Model (ARI): {adjusted_rand_score(students['cluster'], gmm.predict(Xs)):.3f}")
print(f"Borderline students (GMM top probability below 0.8): {(gmm.predict_proba(Xs).max(axis=1) < 0.8).mean():.1%}")

# ---------------------------------------------------------------- 8. business
section("8. Business insights")
df["net_revenue"] = np.where(df["Refund_Requested"] == "Yes", 0, df["Amount_Paid"])
students["net_revenue"] = df.groupby("Student_ID")["net_revenue"].sum()
summary = students.groupby("persona").agg(
    students=("cluster", "size"),
    avg_courses=("n_courses", "mean"),
    completion_rate=("completion_rate", "mean"),
    dropout_rate=("dropout_rate", "mean"),
    refund_rate=("refund_rate", "mean"),
    avg_discount=("avg_discount_pct", "mean"),
    net_revenue_lakh=("net_revenue", lambda s: s.sum() / 1e5),
    revenue_per_student=("net_revenue", "mean"),
).loc[PERSONA_ORDER]
summary.insert(1, "share_%", summary["students"] / summary["students"].sum() * 100)
summary["revenue_share_%"] = summary["net_revenue_lakh"] / summary["net_revenue_lakh"].sum() * 100
summary["placed_%"] = placement["Placed"]
print(summary.round(2).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, col, title in [(ax1, "share_%", "Share of students (%)"), (ax2, "revenue_share_%", "Share of net revenue (%)")]:
    vals = summary[col].to_numpy()
    ax.barh(summary.index, vals, color=BLUE, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + vals.max() * 0.01, i, f"{v:.0f}%", va="center", fontsize=8.5, color="#191919")
    ax.set_title(title); ax.grid(False); ax.set_xlim(0, vals.max() * 1.15)
ax1.invert_yaxis()
plt.tight_layout(); save(fig, "07_size_and_revenue")

leads = (pd.crosstab(students["persona"], students["lead_source"], normalize="index") * 100).loc[PERSONA_ORDER]
fig, ax = plt.subplots(figsize=(9, 3.8))
im = ax.imshow(leads.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=60, aspect="auto")
ax.set_xticks(range(leads.shape[1]), leads.columns, fontsize=8.5)
ax.set_yticks(range(leads.shape[0]), leads.index)
for i in range(leads.shape[0]):
    for j in range(leads.shape[1]):
        v = leads.iat[i, j]
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color="white" if v > 35 else "#191919")
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="% of the persona's students")
ax.set_title("Where each persona comes from (lead source)")
plt.tight_layout(); save(fig, "08_lead_source_by_persona")

# ---------------------------------------------------------------- 9. save
section("9. Save the model and results")
joblib.dump({"pipeline": pipe, "features": FEATURES, "persona_names": persona_names, "k": K},
            MODELS / "segment_model.joblib")
students.reset_index().to_csv(OUT / "train_segments.csv", index=False)
summary.round(3).to_csv(OUT / "segment_summary.csv")
print("Saved models/segment_model.joblib, outputs/train_segments.csv, outputs/segment_summary.csv")

# ---------------------------------------------------------------- 10. holdout
section("10. Test on unseen holdout students")
holdout_df = pd.read_csv(SPLITS / "holdout_enrollments.csv")
assert set(holdout_df["Student_ID"]).isdisjoint(df["Student_ID"]), "a student is in both sets!"

model = joblib.load(MODELS / "segment_model.joblib")
hold = build_student_features(holdout_df)
hold["cluster"] = model["pipeline"].predict(hold[model["features"]])   # predict only, no refitting
hold["persona"] = hold["cluster"].map(model["persona_names"])
hold = hold.join(holdout_df.groupby("Student_ID").agg(placement=("Placement_Status", "first"),
                                                      lead_source=("Lead_Source", "first")))
print(f"HOLDOUT: {len(hold):,} unseen students scored with the saved model")

share = pd.DataFrame({
    "train_%": students["persona"].value_counts(normalize=True) * 100,
    "holdout_%": hold["persona"].value_counts(normalize=True) * 100,
}).loc[PERSONA_ORDER]
hold_z = pd.DataFrame(model["pipeline"].named_steps["scale"].transform(hold[FEATURES]),
                      columns=FEATURES, index=hold.index).groupby(hold["persona"]).mean().loc[PERSONA_ORDER]
share["profile_gap"] = (hold_z - z_named).abs().mean(axis=1)   # avg |difference| in std. devs
hold_place = (pd.crosstab(hold["persona"], hold["placement"], normalize="index") * 100).reindex(
    index=PERSONA_ORDER, columns=PLACE_ORDER).fillna(0)
share["placed_train_%"] = placement["Placed"]
share["placed_holdout_%"] = hold_place["Placed"]
print(share.round(2).to_string())
print("profile_gap = average difference from the training profile in std. devs (below 0.3 = same kind of students)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
y = np.arange(len(PERSONA_ORDER)); h = 0.38
for ax, (a, b), title in [(ax1, ("train_%", "holdout_%"), "Share of students (%)"),
                          (ax2, ("placed_train_%", "placed_holdout_%"), "Placed (%)")]:
    ax.barh(y - h / 2, share[a], height=h, color=BLUE, edgecolor="white", linewidth=1.5, label="Train")
    ax.barh(y + h / 2, share[b], height=h, color=ORANGE, edgecolor="white", linewidth=1.5, label="Holdout (unseen)")
    ax.set_title(title); ax.grid(False)
ax1.set_yticks(y, PERSONA_ORDER); ax1.invert_yaxis()
ax1.legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), ncol=2, frameon=False)
plt.tight_layout(); save(fig, "09_train_vs_holdout")

hold_alone = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(
    StandardScaler().fit_transform(hold[FEATURES]))
print(f"\nARI (saved model vs a fresh clustering of the holdout): {adjusted_rand_score(hold['cluster'], hold_alone):.3f}")
hold.reset_index().to_csv(OUT / "holdout_segments.csv", index=False)
print("Saved outputs/holdout_segments.csv")

# ---------------------------------------------------------------- 11. answer key
section("11. Final check against the answer key")
key = pd.read_csv(EVAL / "answer_key.csv").drop_duplicates("Student_ID").set_index("Student_ID").iloc[:, -1]
print(f"ARI vs answer key - train:   {adjusted_rand_score(key.loc[students.index], students['cluster']):.3f}")
print(f"ARI vs answer key - holdout: {adjusted_rand_score(key.loc[hold.index], hold['cluster']):.3f}")
print("\nHoldout students: answer key (rows) vs persona (columns)")
print(pd.crosstab(key.loc[hold.index].rename("answer_key"), hold["persona"])[PERSONA_ORDER].to_string())

print(f"\nDone. Charts are in outputs/figures/, tables in outputs/.")
