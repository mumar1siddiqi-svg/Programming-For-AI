"""Generate a synthetic student academic risk dataset (300 records).

No student names, IDs, or personal information are included.
A fixed random seed is used for reproducibility.
"""

import numpy as np
import pandas as pd


def generate_dataset(n_records: int = 300, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    previous_gpa = np.clip(rng.normal(loc=2.9, scale=0.58, size=n_records), 1.0, 4.0)
    attendance_pct = np.clip(
        52.0 + 8.8 * previous_gpa + rng.normal(0.0, 11.0, size=n_records), 30.0, 100.0
    )
    study_hours_per_week = np.clip(
        1.5 + 2.0 * previous_gpa + rng.normal(0.0, 3.0, size=n_records), 0.0, 20.0
    )
    quiz_avg = np.clip(
        8.0
        + 0.25 * attendance_pct
        + 0.9 * study_hours_per_week
        + 5.5 * previous_gpa
        + rng.normal(0.0, 9.0, size=n_records),
        0.0,
        100.0,
    )
    assignment_avg = np.clip(
        14.0
        + 0.24 * attendance_pct
        + 0.9 * study_hours_per_week
        + 5.8 * previous_gpa
        + rng.normal(0.0, 8.5, size=n_records),
        0.0,
        100.0,
    )

    hidden_score = (
        0.055 * attendance_pct
        + 0.075 * quiz_avg
        + 0.045 * assignment_avg
        + 0.14 * study_hours_per_week
        + 1.35 * previous_gpa
        + rng.normal(0.0, 1.4, size=n_records)
    )
    threshold = np.quantile(hidden_score, 0.42)
    final_result = np.where(hidden_score < threshold, "Fail", "Pass")

    df = pd.DataFrame(
        {
            "attendance_pct": np.round(attendance_pct, 1),
            "quiz_avg": np.round(quiz_avg, 1),
            "assignment_avg": np.round(assignment_avg, 1),
            "study_hours_per_week": np.round(study_hours_per_week, 1),
            "previous_gpa": np.round(previous_gpa, 2),
            "final_result": final_result,
        }
    )

    # Introduce ~4.3% missing values (13 values) in four columns
    for col in ["attendance_pct", "quiz_avg", "study_hours_per_week", "previous_gpa"]:
        missing_idx = rng.choice(n_records, size=13, replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv("student_risk_data.csv", index=False)
    print(f"Saved student_risk_data.csv with shape {dataset.shape}")
