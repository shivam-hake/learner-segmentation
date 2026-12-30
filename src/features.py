"""
Turn the enrollment-level dataset (one row per student per course) into
one row of behaviour features per student. Used by learner_segmentation.py
(training) and predict_segment.py (scoring), so both build features the same way.
"""
import pandas as pd

FEATURES = [
    "n_courses",              # buying: how many courses the student enrolled in
    "avg_discount_pct",       # buying: average discount used
    "avg_progress_pct",       # engagement
    "avg_logins",             # engagement
    "avg_session_min",        # engagement
    "avg_live_sessions",      # engagement
    "avg_assignments",        # engagement
    "avg_quiz_score",         # performance
    "avg_doubts",             # help-seeking
    "avg_days_since_login",   # recency (higher = inactive longer)
    "completion_rate",        # outcome so far
    "dropout_rate",           # risk
    "refund_rate",            # risk
    "years_of_experience",    # profile
]


def build_student_features(enrollments: pd.DataFrame) -> pd.DataFrame:
    e = enrollments.copy()
    e["is_completed"] = (e["Completion_Status"] == "Completed").astype(int)
    e["is_dropped"] = (e["Completion_Status"] == "Dropped").astype(int)
    e["is_refund"] = (e["Refund_Requested"] == "Yes").astype(int)

    students = e.groupby("Student_ID").agg(
        n_courses=("Course", "size"),
        avg_discount_pct=("Discount_Pct", "mean"),
        avg_progress_pct=("Course_Progress_Pct", "mean"),
        avg_logins=("Num_Logins", "mean"),
        avg_session_min=("Avg_Session_Min", "mean"),
        avg_live_sessions=("Live_Sessions_Attended", "mean"),
        avg_assignments=("Assignments_Submitted", "mean"),
        avg_quiz_score=("Quiz_Avg_Score", "mean"),
        avg_doubts=("Doubts_Raised", "mean"),
        avg_days_since_login=("Days_Since_Last_Login", "mean"),
        completion_rate=("is_completed", "mean"),
        dropout_rate=("is_dropped", "mean"),
        refund_rate=("is_refund", "mean"),
        years_of_experience=("Years_of_Experience", "first"),
    )
    # a student with no quiz in any course (all below 5% progress) gets 0
    students["avg_quiz_score"] = students["avg_quiz_score"].fillna(0)
    return students[FEATURES]
