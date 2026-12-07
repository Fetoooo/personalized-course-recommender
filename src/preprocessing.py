"""
Data Auditing, Cleaning, Feature Engineering, Encoding, and Scaling Pipeline.

Implements:
1. Raw Data Quality Audit (nulls, duplicates, outliers, dirty categories).
2. Cleaning (deduplication, string/typo normalization, domain validation, imputation).
3. Feature Engineering (derived behavioral & academic indices, multi-hot/one-hot/ordinal encoding,
   StandardScaler & MinMaxScaler feature scaling).
4. Saves processed datasets + cleaning summary report to `data/processed/`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

CANONICAL_TRACKS = {
    "core cs": "Core CS",
    "ai & data science": "AI & Data Science",
    "ai_ds": "AI & Data Science",
    "ai & ml": "AI & Data Science",
    "software engineering": "Software Engineering",
    "cybersecurity & networks": "Cybersecurity & Networks",
    "cloud & devops": "Cloud & DevOps",
    "data & systems": "Data & Systems",
}

CANONICAL_STYLES = {
    "visual": "Visual",
    "vsiual": "Visual",
    "hands-on": "Hands-On",
    "hands on": "Hands-On",
    "reading/theory": "Reading/Theory",
    "reading / theory": "Reading/Theory",
    "collaborative": "Collaborative",
    "collabrative": "Collaborative",
}

CANONICAL_DIFFICULTY = {
    "beginner": "Beginner",
    "intermediate": "Intermediate",
    "advanced": "Advanced",
}

DIFFICULTY_ORDINAL = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}

CANONICAL_STATUS = {
    "completed": "Completed",
    "done": "Completed",
    "pass": "Completed",
    "failed": "Failed",
    "fail": "Failed",
    "dropped": "Dropped",
    "withdrawn": "Dropped",
}

LETTER_TO_SCORE = {
    "A": 95.0,
    "A-": 91.0,
    "B+": 88.0,
    "B": 85.0,
    "B-": 81.0,
    "C+": 77.0,
    "C": 72.0,
    "D": 64.0,
    "F": 50.0,
}

LETTER_TO_POINTS = {
    "A": 4.0,
    "A-": 3.7,
    "B+": 3.3,
    "B": 3.0,
    "B-": 2.7,
    "C+": 2.3,
    "C": 2.0,
    "D": 1.0,
    "F": 0.0,
}


def score_to_letter(score: float) -> str:
    if score >= 93:
        return "A"
    if score >= 90:
        return "A-"
    if score >= 87:
        return "B+"
    if score >= 83:
        return "B"
    if score >= 80:
        return "B-"
    if score >= 75:
        return "C+"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


@dataclass
class PipelineResult:
    courses_raw: pd.DataFrame
    students_raw: pd.DataFrame
    enrollments_raw: pd.DataFrame
    courses_clean: pd.DataFrame
    students_clean: pd.DataFrame
    enrollments_clean: pd.DataFrame
    students_features: pd.DataFrame
    basket_matrix: pd.DataFrame
    utility_matrix: pd.DataFrame
    audit_report: Dict[str, Any]


def audit_raw_data(
    courses_raw: pd.DataFrame,
    students_raw: pd.DataFrame,
    enrollments_raw: pd.DataFrame,
) -> Dict[str, Any]:
    """Produce a comprehensive pre-cleaning quality audit report."""
    # Outlier counts on raw data
    student_outliers = {
        "gpa_out_of_range": int(((students_raw["gpa"] < 0) | (students_raw["gpa"] > 4.0)).sum()),
        "study_hours_out_of_range": int(
            ((students_raw["study_hours_per_week"] < 0) | (students_raw["study_hours_per_week"] > 60)).sum()
        ),
        "video_pct_out_of_range": int(
            ((students_raw["video_completion_pct"] < 0) | (students_raw["video_completion_pct"] > 100)).sum()
        ),
    }
    enrollment_outliers = {
        "grade_score_out_of_range": int(
            ((enrollments_raw["grade_score"] < 0) | (enrollments_raw["grade_score"] > 100)).sum()
        ),
        "satisfaction_out_of_range": int(
            ((enrollments_raw["satisfaction_rating"] < 1) | (enrollments_raw["satisfaction_rating"] > 5)).sum()
        ),
    }

    report = {
        "courses": {
            "rows": int(len(courses_raw)),
            "exact_duplicates": int(courses_raw.duplicated().sum()),
            "id_duplicates": int(courses_raw["course_id"].astype(str).str.strip().duplicated().sum()),
            "null_counts": {k: int(v) for k, v in courses_raw.isna().sum().items()},
            "total_nulls": int(courses_raw.isna().sum().sum()),
            "unique_track_variants": int(courses_raw["track"].dropna().nunique()),
        },
        "students": {
            "rows": int(len(students_raw)),
            "exact_duplicates": int(students_raw.duplicated().sum()),
            "id_duplicates": int(students_raw["student_id"].astype(str).str.strip().duplicated().sum()),
            "null_counts": {k: int(v) for k, v in students_raw.isna().sum().items()},
            "total_nulls": int(students_raw.isna().sum().sum()),
            "outliers": student_outliers,
            "unique_style_variants": int(students_raw["learning_style"].dropna().nunique()),
        },
        "enrollments": {
            "rows": int(len(enrollments_raw)),
            "exact_duplicates": int(enrollments_raw.duplicated().sum()),
            "key_duplicates": int(
                enrollments_raw.assign(
                    _sid=enrollments_raw["student_id"].astype(str).str.strip(),
                    _cid=enrollments_raw["course_id"].astype(str).str.strip(),
                    _sem=enrollments_raw["semester"].astype(str).str.strip(),
                )
                .duplicated(subset=["_sid", "_cid", "_sem"])
                .sum()
            ),
            "null_counts": {k: int(v) for k, v in enrollments_raw.isna().sum().items()},
            "total_nulls": int(enrollments_raw.isna().sum().sum()),
            "outliers": enrollment_outliers,
            "unique_status_variants": int(enrollments_raw["completion_status"].dropna().nunique()),
        },
    }
    return report


def _normalize_interests(val: Any) -> str:
    if pd.isna(val) or not str(val).strip():
        return ""
    raw_str = str(val).replace(",", ";")
    parts = [p.strip().lower() for p in raw_str.split(";") if p.strip()]
    canonical = []
    for p in parts:
        mapped = CANONICAL_TRACKS.get(p, p.title())
        if mapped not in canonical:
            canonical.append(mapped)
    return "; ".join(canonical)


def clean_datasets(
    courses_raw: pd.DataFrame,
    students_raw: pd.DataFrame,
    enrollments_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean nulls, duplicates, typos, casing inconsistencies, and outliers."""
    # ------------------------------------------------------------------
    # 1. Clean Courses
    # ------------------------------------------------------------------
    courses = courses_raw.copy()
    courses["course_id"] = courses["course_id"].astype(str).str.strip()
    courses["course_name"] = courses["course_name"].astype(str).str.strip()
    courses["track"] = (
        courses["track"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: CANONICAL_TRACKS.get(x, x.title()))
    )
    courses["difficulty"] = (
        courses["difficulty"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: CANONICAL_DIFFICULTY.get(x, "Intermediate"))
    )
    courses["_nulls"] = courses.isna().sum(axis=1)
    courses = courses.sort_values(["course_id", "_nulls"]).drop_duplicates(subset=["course_id"], keep="first")
    courses = courses.drop(columns=["_nulls"]).reset_index(drop=True)

    # Impute expected_weekly_hours with median per difficulty
    courses["expected_weekly_hours"] = courses["expected_weekly_hours"].fillna(
        courses.groupby("difficulty")["expected_weekly_hours"].transform("median")
    )
    courses["expected_weekly_hours"] = courses["expected_weekly_hours"].fillna(courses["expected_weekly_hours"].median())
    courses["description"] = courses["description"].fillna("Course syllabus and practical lab modules.")
    courses["prerequisites"] = courses["prerequisites"].fillna("None")
    courses["difficulty_level"] = courses["difficulty"].map(DIFFICULTY_ORDINAL).astype(int)
    courses["prereq_list"] = courses["prerequisites"].apply(
        lambda x: [] if pd.isna(x) or str(x).strip() in ("", "None", "nan") else [p.strip() for p in str(x).split(";") if p.strip()]
    )

    # ------------------------------------------------------------------
    # 2. Clean Students
    # ------------------------------------------------------------------
    students = students_raw.copy()
    students["student_id"] = students["student_id"].astype(str).str.strip()
    # Keep row with fewest nulls when deduplicating student_id
    students["_nulls"] = students.isna().sum(axis=1)
    students = students.sort_values(["student_id", "_nulls"]).drop_duplicates(subset=["student_id"], keep="first")
    students = students.drop(columns=["_nulls"]).reset_index(drop=True)

    # Normalize categorical strings
    students["learning_style"] = students["learning_style"].apply(
        lambda x: np.nan if pd.isna(x) else CANONICAL_STYLES.get(str(x).strip().lower(), np.nan)
    )
    students["learning_style"] = students["learning_style"].fillna(students["learning_style"].mode()[0])

    students["interests"] = students["interests"].apply(_normalize_interests)
    # Fallback mode for empty interests
    non_empty_interests = students.loc[students["interests"] != "", "interests"]
    default_interest = non_empty_interests.mode()[0] if not non_empty_interests.empty else "AI & Data Science"
    students.loc[students["interests"] == "", "interests"] = default_interest

    # Invalidate impossible domain values -> NaN before imputation
    domain_bounds = {
        "gpa": (0.0, 4.0),
        "study_hours_per_week": (1.0, 50.0),
        "video_completion_pct": (0.0, 100.0),
        "quiz_avg_score": (0.0, 100.0),
        "attendance_rate": (0.0, 100.0),
        "forum_posts": (0.0, 60.0),
    }
    for col, (lo, hi) in domain_bounds.items():
        students[col] = pd.to_numeric(students[col], errors="coerce")
        students.loc[(students[col] < lo) | (students[col] > hi), col] = np.nan
        # Impute with median
        students[col] = students[col].fillna(round(float(students[col].median()), 2))

    # IQR-aware soft capping for study_hours_per_week & forum_posts
    for col in ["study_hours_per_week", "forum_posts"]:
        q1, q3 = students[col].quantile(0.25), students[col].quantile(0.75)
        iqr = q3 - q1
        lower = max(domain_bounds[col][0], q1 - 1.5 * iqr)
        upper = min(domain_bounds[col][1], q3 + 1.5 * iqr)
        students[col] = students[col].clip(lower, upper)

    students["forum_posts"] = students["forum_posts"].round().astype(int)
    students["semester_level"] = students["semester_level"].fillna(students["semester_level"].median()).astype(int)

    # ------------------------------------------------------------------
    # 3. Clean Enrollments
    # ------------------------------------------------------------------
    enr = enrollments_raw.copy()
    enr["student_id"] = enr["student_id"].astype(str).str.strip()
    enr["course_id"] = enr["course_id"].astype(str).str.strip()
    enr["semester"] = enr["semester"].astype(str).str.strip()

    # Keep valid student/course references only
    valid_sids = set(students["student_id"])
    valid_cids = set(courses["course_id"])
    enr = enr[enr["student_id"].isin(valid_sids) & enr["course_id"].isin(valid_cids)].copy()

    # Normalize completion_status
    enr["completion_status"] = enr["completion_status"].apply(
        lambda x: np.nan if pd.isna(x) else CANONICAL_STATUS.get(str(x).strip().lower(), np.nan)
    )

    # Deduplicate (keep record with fewest nulls per student-course-semester, then per student-course latest)
    enr["_nulls"] = enr.isna().sum(axis=1)
    enr = enr.sort_values(["student_id", "course_id", "semester", "_nulls"]).drop_duplicates(
        subset=["student_id", "course_id", "semester"], keep="first"
    )
    enr = enr.drop(columns=["_nulls"]).reset_index(drop=True)

    # Validate numeric ranges
    enr["grade_score"] = pd.to_numeric(enr["grade_score"], errors="coerce")
    enr.loc[(enr["grade_score"] < 0) | (enr["grade_score"] > 100), "grade_score"] = np.nan

    enr["satisfaction_rating"] = pd.to_numeric(enr["satisfaction_rating"], errors="coerce")
    enr.loc[(enr["satisfaction_rating"] < 1) | (enr["satisfaction_rating"] > 5), "satisfaction_rating"] = np.nan

    enr["time_spent_hours"] = pd.to_numeric(enr["time_spent_hours"], errors="coerce")
    enr.loc[(enr["time_spent_hours"] <= 0) | (enr["time_spent_hours"] > 250), "time_spent_hours"] = np.nan

    # Recover grade_score from grade_letter when available
    missing_score_mask = enr["grade_score"].isna() & enr["grade_letter"].notna()
    enr.loc[missing_score_mask, "grade_score"] = (
        enr.loc[missing_score_mask, "grade_letter"].astype(str).str.strip().map(LETTER_TO_SCORE)
    )

    # Impute remaining missing grade_score with course median -> global median
    course_median_grade = enr.groupby("course_id")["grade_score"].transform("median")
    enr["grade_score"] = enr["grade_score"].fillna(course_median_grade).fillna(enr["grade_score"].median()).round(1)

    # Recompute / recover grade_letter & grade_points consistently
    enr["grade_letter"] = enr["grade_score"].apply(score_to_letter)
    enr["grade_points"] = enr["grade_letter"].map(LETTER_TO_POINTS)

    # Impute completion_status if missing based on grade_score
    missing_status = enr["completion_status"].isna()
    enr.loc[missing_status, "completion_status"] = np.where(
        enr.loc[missing_status, "grade_score"] >= 60.0, "Completed", "Failed"
    )

    # Impute satisfaction_rating & time_spent_hours using course medians
    enr["satisfaction_rating"] = (
        enr["satisfaction_rating"]
        .fillna(enr.groupby("course_id")["satisfaction_rating"].transform("median"))
        .fillna(enr["satisfaction_rating"].median())
        .round()
        .clip(1, 5)
        .astype(int)
    )
    enr["time_spent_hours"] = (
        enr["time_spent_hours"]
        .fillna(enr.groupby("course_id")["time_spent_hours"].transform("median"))
        .fillna(enr["time_spent_hours"].median())
        .round(1)
    )

    # Composite preference rating (1..5 scale) combining academic performance + satisfaction
    enr["preference_rating"] = (0.6 * (enr["grade_score"] / 20.0) + 0.4 * enr["satisfaction_rating"]).round(3)

    return courses, students, enr


def engineer_features(
    courses: pd.DataFrame,
    students: pd.DataFrame,
    enrollments: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create engineered student features, apply one-hot/multi-hot/ordinal encoding,
    apply StandardScaler & MinMaxScaler, and build basket + utility matrices.
    """
    # ------------------------------------------------------------------
    # 1. Aggregate behavioral & academic history per student
    # ------------------------------------------------------------------
    completed_enr = enrollments[enrollments["completion_status"] == "Completed"]
    agg_all = enrollments.groupby("student_id").agg(
        total_enrollments=("course_id", "count"),
        avg_course_grade=("grade_score", "mean"),
        avg_satisfaction=("satisfaction_rating", "mean"),
        total_time_spent=("time_spent_hours", "sum"),
    )
    agg_comp = completed_enr.groupby("student_id").agg(
        completed_courses_count=("course_id", "count"),
    )
    failed_enr = enrollments[enrollments["completion_status"].isin(["Failed", "Dropped"])]
    agg_fail = failed_enr.groupby("student_id").agg(
        failed_or_dropped_count=("course_id", "count"),
    )

    feat = students.set_index("student_id").join([agg_all, agg_comp, agg_fail], how="left").reset_index()
    for col in ["total_enrollments", "completed_courses_count", "failed_or_dropped_count"]:
        feat[col] = feat[col].fillna(0).astype(int)
    feat["avg_course_grade"] = feat["avg_course_grade"].fillna(feat["gpa"] * 22.0 + 12.0).round(2)
    feat["avg_satisfaction"] = feat["avg_satisfaction"].fillna(3.5).round(2)
    feat["total_time_spent"] = feat["total_time_spent"].fillna(0.0).round(1)

    # Derived Composite Features
    feat["engagement_index"] = (
        0.35 * feat["video_completion_pct"]
        + 0.30 * feat["quiz_avg_score"]
        + 0.25 * feat["attendance_rate"]
        + 0.10 * np.minimum(feat["forum_posts"] * 4.0, 100.0)
    ).round(2)

    feat["learning_efficiency"] = (feat["avg_course_grade"] / (feat["study_hours_per_week"] + 1.0)).round(3)

    # Extract primary & secondary interest
    feat["primary_interest"] = feat["interests"].apply(lambda s: s.split(";")[0].strip() if s else "AI & Data Science")
    feat["secondary_interest"] = feat["interests"].apply(
        lambda s: s.split(";")[1].strip() if len(s.split(";")) > 1 else s.split(";")[0].strip()
    )

    # ------------------------------------------------------------------
    # 2. Encoding: Multi-Hot Interests & One-Hot Learning Style
    # ------------------------------------------------------------------
    all_tracks = sorted(
        {
            "AI & Data Science",
            "Software Engineering",
            "Cybersecurity & Networks",
            "Cloud & DevOps",
            "Data & Systems",
        }
    )
    for track in all_tracks:
        col_name = f"interest_{track}"
        feat[col_name] = feat["interests"].apply(lambda s, t=track: int(t in [x.strip() for x in s.split(";")]))

    style_dummies = pd.get_dummies(feat["learning_style"], prefix="style", dtype=int)
    feat = pd.concat([feat, style_dummies], axis=1)

    # ------------------------------------------------------------------
    # 3. Scaling: StandardScaler (_z) & MinMaxScaler (_norm)
    # ------------------------------------------------------------------
    scale_cols = [
        "gpa",
        "study_hours_per_week",
        "video_completion_pct",
        "quiz_avg_score",
        "forum_posts",
        "attendance_rate",
        "engagement_index",
        "learning_efficiency",
        "avg_course_grade",
    ]
    std_scaler = StandardScaler()
    mm_scaler = MinMaxScaler()

    std_vals = std_scaler.fit_transform(feat[scale_cols])
    mm_vals = mm_scaler.fit_transform(feat[scale_cols])

    for i, col in enumerate(scale_cols):
        feat[f"{col}_z"] = np.round(std_vals[:, i], 4)
        feat[f"{col}_norm"] = np.round(mm_vals[:, i], 4)

    # ------------------------------------------------------------------
    # 4. Transaction Basket Matrix for Association Rule Mining
    # ------------------------------------------------------------------
    all_course_ids = sorted(courses["course_id"].unique())
    basket = (
        completed_enr.assign(taken=1)
        .pivot_table(index="student_id", columns="course_id", values="taken", aggfunc="max", fill_value=0)
        .reindex(index=feat["student_id"], columns=all_course_ids, fill_value=0)
        .astype(bool)
    )

    # ------------------------------------------------------------------
    # 5. Student-Course Utility Matrix for Collaborative Filtering
    # ------------------------------------------------------------------
    utility = (
        enrollments.pivot_table(
            index="student_id", columns="course_id", values="preference_rating", aggfunc="mean"
        )
        .reindex(index=feat["student_id"], columns=all_course_ids)
    )

    return feat, basket, utility


def run_preprocessing_pipeline(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    auto_generate_if_missing: bool = True,
) -> PipelineResult:
    """Execute full audit -> clean -> feature engineering pipeline and persist outputs."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    required = [raw_path / "courses_raw.csv", raw_path / "students_raw.csv", raw_path / "enrollments_raw.csv"]
    if not all(p.exists() for p in required):
        if auto_generate_if_missing:
            from src.data_generator import generate_raw_datasets

            generate_raw_datasets(output_dir=raw_path)
        else:
            raise FileNotFoundError(f"Missing raw files in {raw_path}")

    courses_raw = pd.read_csv(raw_path / "courses_raw.csv")
    students_raw = pd.read_csv(raw_path / "students_raw.csv")
    enrollments_raw = pd.read_csv(raw_path / "enrollments_raw.csv")

    audit_report = audit_raw_data(courses_raw, students_raw, enrollments_raw)
    courses_clean, students_clean, enrollments_clean = clean_datasets(courses_raw, students_raw, enrollments_raw)
    students_features, basket_matrix, utility_matrix = engineer_features(
        courses_clean, students_clean, enrollments_clean
    )

    audit_report["after_cleaning"] = {
        "courses_rows": int(len(courses_clean)),
        "students_rows": int(len(students_clean)),
        "enrollments_rows": int(len(enrollments_clean)),
        "remaining_nulls": int(
            courses_clean.isna().sum().sum()
            + students_clean.isna().sum().sum()
            + enrollments_clean.isna().sum().sum()
        ),
        "engineered_feature_columns": int(students_features.shape[1]),
    }

    # Persist processed artifacts
    courses_clean.to_csv(proc_path / "courses_clean.csv", index=False)
    students_clean.to_csv(proc_path / "students_clean.csv", index=False)
    enrollments_clean.to_csv(proc_path / "enrollments_clean.csv", index=False)
    students_features.to_csv(proc_path / "students_features.csv", index=False)
    basket_matrix.astype(int).to_csv(proc_path / "course_basket_matrix.csv")
    utility_matrix.to_csv(proc_path / "student_course_utility_matrix.csv")
    (proc_path / "cleaning_audit_report.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    return PipelineResult(
        courses_raw=courses_raw,
        students_raw=students_raw,
        enrollments_raw=enrollments_raw,
        courses_clean=courses_clean,
        students_clean=students_clean,
        enrollments_clean=enrollments_clean,
        students_features=students_features,
        basket_matrix=basket_matrix,
        utility_matrix=utility_matrix,
        audit_report=audit_report,
    )
