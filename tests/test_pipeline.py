"""End-to-end tests for the Personalized Course Recommendation Data Mining pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from src.association_mining import mine_course_associations, recommend_from_association_rules
from src.collaborative_filtering import CollaborativeFilteringEngine, evaluate_cf_models
from src.data_generator import generate_raw_datasets
from src.preprocessing import audit_raw_data, run_preprocessing_pipeline
from src.recommender import HybridCourseRecommender, StudentProfile


@pytest.fixture(scope="module")
def pipeline_data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    raw_dir = tmp / "raw"
    proc_dir = tmp / "processed"
    generate_raw_datasets(output_dir=raw_dir, n_students=250, seed=42)
    return run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, auto_generate_if_missing=False)


def test_raw_data_is_genuinely_dirty(pipeline_data):
    audit = pipeline_data.audit_report
    assert audit["students"]["total_nulls"] > 0
    assert audit["enrollments"]["total_nulls"] > 0
    assert audit["students"]["id_duplicates"] > 0
    assert audit["enrollments"]["key_duplicates"] > 0
    assert audit["students"]["outliers"]["gpa_out_of_range"] > 0


def test_cleaning_removes_nulls_duplicates_and_outliers(pipeline_data):
    assert pipeline_data.audit_report["after_cleaning"]["remaining_nulls"] == 0
    assert pipeline_data.students_clean["student_id"].is_unique
    assert pipeline_data.courses_clean["course_id"].is_unique
    assert (pipeline_data.students_clean["gpa"].between(0.0, 4.0)).all()
    assert (pipeline_data.students_clean["study_hours_per_week"].between(1.0, 50.0)).all()
    assert (pipeline_data.enrollments_clean["grade_score"].between(0.0, 100.0)).all()
    assert set(pipeline_data.students_clean["learning_style"].unique()).issubset(
        {"Visual", "Hands-On", "Reading/Theory", "Collaborative"}
    )


def test_feature_engineering_and_scaling(pipeline_data):
    feat = pipeline_data.students_features
    assert "engagement_index" in feat.columns
    assert "learning_efficiency" in feat.columns
    assert abs(feat["gpa_z"].mean()) < 1e-3
    assert feat["gpa_norm"].min() >= -1e-6
    assert feat["gpa_norm"].max() <= 1.0 + 1e-6
    assert pipeline_data.basket_matrix.dtypes.unique().tolist() == [np.dtype("bool")]


def test_apriori_and_fpgrowth_consistency(pipeline_data):
    mining = mine_course_associations(
        pipeline_data.basket_matrix,
        min_support=0.08,
        min_confidence=0.50,
        min_lift=1.10,
        max_len=3,
    )
    assert len(mining.apriori_itemsets) == len(mining.fpgrowth_itemsets)
    assert len(mining.apriori_rules) == len(mining.fpgrowth_rules)
    assert not mining.fpgrowth_rules.empty
    rule_recs = recommend_from_association_rules(["CS101", "CS102"], mining.fpgrowth_rules)
    assert isinstance(rule_recs, dict)


def test_collaborative_filtering_and_hybrid_path(pipeline_data):
    eval_df = evaluate_cf_models(pipeline_data.utility_matrix, pipeline_data.students_features, k=5)
    assert len(eval_df) == 4
    assert (eval_df["RMSE"] > 0).all()

    mining = mine_course_associations(pipeline_data.basket_matrix, min_support=0.08, min_confidence=0.50, min_lift=1.10)
    cf = CollaborativeFilteringEngine(pipeline_data.utility_matrix, pipeline_data.students_features)
    rec = HybridCourseRecommender(
        pipeline_data.courses_clean,
        pipeline_data.students_features,
        pipeline_data.enrollments_clean,
        cf,
        mining.fpgrowth_rules,
    )

    # Custom student with initial foundations
    custom = StudentProfile(
        student_id="TEST_CUSTOM",
        completed_courses=["CS101", "MATH101"],
        course_grades={"CS101": 90.0, "MATH101": 85.0},
        gpa=3.4,
        interests=["AI & Data Science"],
        study_hours_per_week=18.0,
        video_completion_pct=85.0,
        quiz_avg_score=84.0,
        attendance_rate=90.0,
        forum_posts=6,
        learning_style="Hands-On",
    )
    recs = rec.recommend_courses(custom, top_n=5, only_eligible=True)
    assert not recs.empty
    assert recs["prereqs_met"].all()

    roadmap = rec.generate_learning_path(custom, n_semesters=3, courses_per_semester=2)
    assert len(roadmap) >= 1
    seen = set(custom.completed_courses)
    course_prereqs = dict(zip(pipeline_data.courses_clean["course_id"], pipeline_data.courses_clean["prereq_list"]))
    for term in roadmap:
        for c in term["courses"]:
            cid = c["course_id"]
            assert all(p in seen for p in course_prereqs[cid])
        for c in term["courses"]:
            seen.add(c["course_id"])
