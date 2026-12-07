"""
Personalized Course Recommendation Application (Streamlit Interface).

Data Mining Final Project — Combines:
- Raw Data Auditing, Cleaning, Feature Engineering, Encoding & Scaling
- Exploration (Before Cleaning) & Post-Preparation (After Cleaning) Visuals
- Association Rule Mining (Apriori & FP-Growth)
- Collaborative Filtering (User-CF, Item-CF, SVD, Hybrid Ensemble)
- Personalized Course Recommendations & Prerequisite-Valid Learning Paths
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.association_mining import build_rule_network, mine_course_associations
from src.collaborative_filtering import CollaborativeFilteringEngine, evaluate_cf_models
from src.data_generator import LEARNING_STYLES, TRACK_CHOICES, generate_raw_datasets
from src.preprocessing import run_preprocessing_pipeline
from src.recommender import HybridCourseRecommender, StudentProfile
from src.visualizations import (
    plotly_association_rules_scatter,
    plotly_categorical_normalization,
    plotly_cf_evaluation,
    plotly_feature_correlation_heatmap,
    plotly_missing_values_comparison,
    plotly_outliers_before_after,
    plotly_rule_network,
    plotly_scaling_comparison,
    plotly_track_performance,
)

st.set_page_config(
    page_title="Personalized Course Recommender | Data Mining",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for metric cards and term roadmap boxes
st.markdown(
    """
    <style>
    .term-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .course-pill {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 2px 8px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Running Data Mining pipeline & training models...")
def load_pipeline_and_models():
    pipeline = run_preprocessing_pipeline(auto_generate_if_missing=True)
    cf_engine = CollaborativeFilteringEngine(
        pipeline.utility_matrix,
        student_features=pipeline.students_features,
        n_svd_factors=10,
        k_neighbors=20,
    )
    default_mining = mine_course_associations(
        pipeline.basket_matrix,
        min_support=0.08,
        min_confidence=0.55,
        min_lift=1.15,
        max_len=3,
    )
    cf_eval = evaluate_cf_models(
        pipeline.utility_matrix,
        student_features=pipeline.students_features,
        test_ratio=0.2,
        k=5,
    )
    recommender = HybridCourseRecommender(
        courses_clean=pipeline.courses_clean,
        students_features=pipeline.students_features,
        enrollments_clean=pipeline.enrollments_clean,
        cf_engine=cf_engine,
        rules_df=default_mining.fpgrowth_rules,
    )
    return pipeline, cf_engine, default_mining, cf_eval, recommender


pipeline, cf_engine, default_mining, cf_eval, recommender = load_pipeline_and_models()
audit = pipeline.audit_report

# =============================================================================
# SIDEBAR CONFIGURATION
# =============================================================================
with st.sidebar:
    st.title("🎓 Course Recommender")
    st.caption("Data Mining Final Project • Hybrid Mining + CF Engine")

    st.subheader("Pipeline Overview")
    raw_nulls = (
        audit["courses"]["total_nulls"]
        + audit["students"]["total_nulls"]
        + audit["enrollments"]["total_nulls"]
    )
    raw_dups = (
        audit["courses"]["id_duplicates"]
        + audit["students"]["id_duplicates"]
        + audit["enrollments"]["key_duplicates"]
    )
    col_a, col_b = st.columns(2)
    col_a.metric("Raw Nulls Fixed", f"{raw_nulls:,}", delta="0 left")
    col_b.metric("Duplicates Removed", f"{raw_dups:,}")
    st.metric("Clean Enrollments", f"{audit['after_cleaning']['enrollments_rows']:,}")

    st.divider()
    st.subheader("Hybrid Recommender Settings")
    cf_method_label = st.selectbox(
        "Collaborative Filtering Engine",
        options=[
            ("Hybrid CF Ensemble", "hybrid_cf"),
            ("Item-Based CF", "item_cf"),
            ("User-Based CF", "user_cf"),
            ("SVD Matrix Factorization", "svd"),
        ],
        format_func=lambda x: x[0],
    )
    cf_method = cf_method_label[1]

    w_rule = st.slider("Association Rules Weight", 0.0, 1.0, 0.30, 0.05)
    w_cf = st.slider("Collaborative Filtering Weight", 0.0, 1.0, 0.40, 0.05)
    w_prof = st.slider("Profile & Behavior Fit Weight", 0.0, 1.0, 0.30, 0.05)
    w_sum = max(w_rule + w_cf + w_prof, 1e-6)
    norm_weights = (w_rule / w_sum, w_cf / w_sum, w_prof / w_sum)

    st.divider()
    if st.button("Regenerate Raw Dataset & Refresh", width="stretch"):
        generate_raw_datasets()
        st.cache_resource.clear()
        st.rerun()

# =============================================================================
# MAIN HEADER & TABS
# =============================================================================
st.title("Personalized Course Recommendation Application")
st.markdown(
    "Recommends tailored courses and multi-semester learning paths using **Association Rule Mining (Apriori & FP-Growth)**, "
    "**Collaborative Filtering (User-CF, Item-CF, SVD)**, and **Student Behavioral Profiles**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Course & Path Recommender",
        "🧹 Cleaning & Feature Pipeline",
        "🔗 Association Rules (Apriori vs FP-Growth)",
        "🤝 Collaborative Filtering & Evaluation",
    ]
)

# =============================================================================
# TAB 1: PERSONALIZED COURSE & LEARNING PATH RECOMMENDER
# =============================================================================
with tab1:
    mode = st.radio(
        "Student Input Mode",
        ["Select Existing Student", "Build Custom Student Profile"],
        horizontal=True,
    )

    all_course_ids = sorted(pipeline.courses_clean["course_id"].tolist())
    course_name_lookup = dict(zip(pipeline.courses_clean["course_id"], pipeline.courses_clean["course_name"]))

    if mode == "Select Existing Student":
        student_ids = sorted(pipeline.students_features["student_id"].tolist())
        selected_sid = st.selectbox("Choose Student ID", student_ids, index=0)
        profile = recommender.get_existing_student_profile(selected_sid)
        feat_row = pipeline.students_features.loc[pipeline.students_features["student_id"] == selected_sid].iloc[0]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("GPA", f"{profile.gpa:.2f} / 4.0")
        m2.metric("Completed Courses", f"{len(profile.completed_courses)}")
        m3.metric("Study Hours / Wk", f"{profile.study_hours_per_week:.1f} hrs")
        m4.metric("Engagement Index", f"{feat_row['engagement_index']:.1f}%")
        m5.metric("Learning Style", profile.learning_style)

        with st.expander("View Student's Completed Courses & Interests", expanded=False):
            st.write(f"**Interests:** {', '.join(profile.interests)}")
            if profile.completed_courses:
                hist_df = pipeline.enrollments_clean[
                    pipeline.enrollments_clean["student_id"] == selected_sid
                ].merge(pipeline.courses_clean[["course_id", "course_name", "track", "difficulty"]], on="course_id")
                st.dataframe(
                    hist_df[
                        [
                            "course_id",
                            "course_name",
                            "track",
                            "semester",
                            "grade_score",
                            "grade_letter",
                            "satisfaction_rating",
                            "completion_status",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.subheader("Configure Custom Student Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            custom_gpa = st.slider("Previous GPA", 1.5, 4.0, 3.35, 0.05)
            custom_interests = st.multiselect(
                "Interests / Tracks (in priority order)",
                TRACK_CHOICES,
                default=["AI & Data Science", "Cloud & DevOps"],
            )
            custom_style = st.selectbox("Preferred Learning Style", LEARNING_STYLES, index=1)
        with c2:
            custom_hours = st.slider("Study Hours per Week", 4.0, 40.0, 16.0, 1.0)
            custom_video = st.slider("Video Completion (%)", 20.0, 100.0, 82.0, 2.0)
            custom_quiz = st.slider("Average Quiz Score (%)", 35.0, 100.0, 80.0, 2.0)
        with c3:
            custom_att = st.slider("Attendance Rate (%)", 40.0, 100.0, 88.0, 2.0)
            custom_forum = st.slider("Forum Posts / Term", 0, 30, 8, 1)
            custom_completed = st.multiselect(
                "Completed Courses",
                options=all_course_ids,
                default=["CS101", "CS102", "MATH101", "DS210"],
                format_func=lambda cid: f"{cid} - {course_name_lookup.get(cid, cid)}",
            )

        default_grade = float(custom_gpa * 22.0 + 12.0)
        profile = StudentProfile(
            student_id="CUSTOM_STUDENT",
            completed_courses=custom_completed,
            course_grades={cid: default_grade for cid in custom_completed},
            gpa=custom_gpa,
            interests=custom_interests if custom_interests else ["AI & Data Science"],
            study_hours_per_week=custom_hours,
            video_completion_pct=custom_video,
            quiz_avg_score=custom_quiz,
            attendance_rate=custom_att,
            forum_posts=custom_forum,
            learning_style=custom_style,
        )

    st.divider()
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    top_n = ctrl1.slider("Top-N Recommendations", 3, 12, 6)
    only_eligible = ctrl2.checkbox("Only Prerequisite-Eligible Courses", value=True)
    n_sems = ctrl3.slider("Learning Path Terms", 1, 4, 3)
    target_track = ctrl4.selectbox("Target Track Focus (Path)", ["Auto (From Interests)"] + TRACK_CHOICES)

    recs_df = recommender.recommend_courses(
        profile,
        top_n=top_n,
        only_eligible=only_eligible,
        cf_method=cf_method,
        weights=norm_weights,
    )

    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.subheader("Top Personalized Course Recommendations")
        if recs_df.empty:
            st.warning("No eligible uncompleted courses found with current filters.")
        else:
            st.dataframe(
                recs_df[
                    [
                        "course_id",
                        "course_name",
                        "track",
                        "difficulty",
                        "match_score",
                        "rule_score",
                        "cf_pred_rating",
                        "profile_score",
                        "prereqs_met",
                    ]
                ].rename(
                    columns={
                        "course_id": "ID",
                        "course_name": "Course",
                        "track": "Track",
                        "difficulty": "Level",
                        "match_score": "Match %",
                        "rule_score": "Rule %",
                        "cf_pred_rating": "CF Rating (/5)",
                        "profile_score": "Profile %",
                        "prereqs_met": "Eligible",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            st.markdown("#### Recommendation Explanations")
            for _, row in recs_df.head(5).iterrows():
                st.markdown(
                    f"- **{row['course_id']} — {row['course_name']}** (`{row['match_score']}%` match): "
                    f"{row['why_recommended']}"
                )

    with right_col:
        st.subheader("Personalized Learning Path Roadmap")
        track_arg = None if target_track == "Auto (From Interests)" else target_track
        roadmap = recommender.generate_learning_path(
            profile,
            n_semesters=n_sems,
            courses_per_semester=3,
            target_track=track_arg,
        )
        if not roadmap:
            st.info("Student has already completed all reachable courses!")
        else:
            for term in roadmap:
                courses_html = "".join(
                    f"<div style='margin-top:6px;'>"
                    f"<span class='course-pill'>{c['course_id']}</span> "
                    f"<b style='color:#0f172a;'>{c['course_name']}</b> "
                    f"<span style='color:#475569;font-size:0.85rem;'>({c['track']} • {c['difficulty']} • {c['weekly_hours']}h/wk • Match {c['match_score']}%)</span>"
                    f"</div>"
                    for c in term["courses"]
                )
                st.markdown(
                    f"""
                    <div class="term-card">
                        <div style="font-weight:700;font-size:1.02rem;color:#0f172a;">
                            {term['semester_label']} &nbsp;·&nbsp;
                            <span style="color:#2563eb;">{term['total_credits']} Credits</span> &nbsp;·&nbsp;
                            <span style="color:#475569;">{term['total_weekly_hours']} hrs/week</span>
                        </div>
                        {courses_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Peer similarity insight
        pref_ratings = {
            cid: float(min(5.0, max(1.0, 0.6 * (profile.course_grades.get(cid, 80.0) / 20.0) + 1.4)))
            for cid in profile.completed_courses
        }
        peers = cf_engine.get_similar_students(
            pref_ratings,
            profile_vector=recommender._build_profile_vector(profile),
            top_n=4,
            exclude_student_id=profile.student_id if profile.student_id != "CUSTOM_STUDENT" else None,
        )
        if peers:
            st.markdown("#### Most Similar Peer Profiles (User-CF)")
            peer_df = pd.DataFrame(peers, columns=["Peer Student ID", "Similarity"])
            st.dataframe(peer_df, width="stretch", hide_index=True)

# =============================================================================
# TAB 2: DATA CLEANING & FEATURE ENGINEERING PIPELINE
# =============================================================================
with tab2:
    st.subheader("1. Raw Data Audit vs Cleaned & Engineered Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Raw -> Clean Students",
        f"{audit['after_cleaning']['students_rows']}",
        delta=f"-{audit['students']['rows'] - audit['after_cleaning']['students_rows']} dups",
    )
    c2.metric(
        "Raw -> Clean Enrollments",
        f"{audit['after_cleaning']['enrollments_rows']:,}",
        delta=f"-{audit['enrollments']['rows'] - audit['after_cleaning']['enrollments_rows']} dups",
    )
    c3.metric("Total Raw Nulls Imputed", f"{raw_nulls:,}", delta="0 nulls remaining")
    c4.metric("Engineered Student Features", f"{audit['after_cleaning']['engineered_feature_columns']}")

    st.markdown("### Exploration Phase Visuals (Before Cleaning)")
    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(
            plotly_missing_values_comparison(pipeline.students_raw, pipeline.enrollments_raw),
            width="stretch",
        )
    with v2:
        st.plotly_chart(
            plotly_outliers_before_after(pipeline.students_raw, pipeline.students_clean),
            width="stretch",
        )

    st.plotly_chart(
        plotly_categorical_normalization(pipeline.students_raw, pipeline.students_clean),
        width="stretch",
    )

    st.divider()
    st.markdown("### Post-Preparation Visuals (After Cleaning, Encoding & Scaling)")
    selected_scale_feat = st.selectbox(
        "Inspect Feature Scaling Transformation (Cleaned vs StandardScaler vs MinMaxScaler)",
        ["engagement_index", "gpa", "study_hours_per_week", "learning_efficiency", "avg_course_grade"],
    )
    st.plotly_chart(
        plotly_scaling_comparison(pipeline.students_features, feature=selected_scale_feat),
        width="stretch",
    )

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            plotly_feature_correlation_heatmap(pipeline.students_features),
            width="stretch",
        )
    with p2:
        st.plotly_chart(
            plotly_track_performance(pipeline.courses_clean, pipeline.enrollments_clean),
            width="stretch",
        )

    with st.expander("Inspect Raw vs Cleaned & Engineered Tables"):
        inspect_choice = st.selectbox(
            "Select Table",
            [
                "students_raw (Dirty)",
                "students_features (Cleaned + Encoded + Scaled)",
                "enrollments_raw (Dirty)",
                "enrollments_clean (Cleaned)",
                "courses_clean",
            ],
        )
        table_map = {
            "students_raw (Dirty)": pipeline.students_raw,
            "students_features (Cleaned + Encoded + Scaled)": pipeline.students_features,
            "enrollments_raw (Dirty)": pipeline.enrollments_raw,
            "enrollments_clean (Cleaned)": pipeline.enrollments_clean,
            "courses_clean": pipeline.courses_clean,
        }
        st.dataframe(table_map[inspect_choice].head(50), width="stretch")

# =============================================================================
# TAB 3: ASSOCIATION RULE MINING (APRIORI vs FP-GROWTH)
# =============================================================================
with tab3:
    st.subheader("Association Rule Mining: Apriori vs FP-Growth")
    s1, s2, s3, s4 = st.columns(4)
    min_sup = s1.slider("Min Support", 0.04, 0.30, 0.08, 0.01)
    min_conf = s2.slider("Min Confidence", 0.30, 0.95, 0.55, 0.05)
    min_lift = s3.slider("Min Lift", 1.0, 3.0, 1.15, 0.05)
    max_len = s4.slider("Max Itemset Length", 2, 4, 3, 1)

    mining_res = mine_course_associations(
        pipeline.basket_matrix,
        min_support=min_sup,
        min_confidence=min_conf,
        min_lift=min_lift,
        max_len=max_len,
    )

    st.markdown("#### Algorithm Benchmark Comparison")
    st.dataframe(mining_res.benchmark, width="stretch", hide_index=True)

    r_left, r_right = st.columns(2)
    with r_left:
        st.plotly_chart(
            plotly_association_rules_scatter(mining_res.fpgrowth_rules, title_suffix="FP-Growth"),
            width="stretch",
        )
    with r_right:
        rule_net = build_rule_network(mining_res.fpgrowth_rules, top_n=35)
        st.plotly_chart(
            plotly_rule_network(rule_net, pipeline.courses_clean),
            width="stretch",
        )

    st.markdown("#### Discovered Course Association Rules")
    filter_course = st.text_input("Filter rules containing Course ID (e.g. AI301, CS201, SEC210):", "")
    display_rules = mining_res.fpgrowth_rules[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift", "leverage", "conviction"]
    ].copy()
    if filter_course.strip():
        q = filter_course.strip().upper()
        display_rules = display_rules[
            display_rules["antecedents_str"].str.contains(q) | display_rules["consequents_str"].str.contains(q)
        ]
    st.dataframe(display_rules.head(100), width="stretch", hide_index=True)

# =============================================================================
# TAB 4: COLLABORATIVE FILTERING & MODEL EVALUATION
# =============================================================================
with tab4:
    st.subheader("Collaborative Filtering Benchmark (Hold-Out Evaluation)")
    st.caption(
        "20% of observed ratings per student (with ≥5 enrollments) are held out to evaluate "
        "rating prediction accuracy (RMSE, MAE) and Top-5 ranking quality (Precision@5, Recall@5)."
    )

    e1, e2 = st.columns([1.0, 1.4])
    with e1:
        st.dataframe(cf_eval, width="stretch", hide_index=True)
    with e2:
        st.plotly_chart(plotly_cf_evaluation(cf_eval), width="stretch")

    st.divider()
    st.subheader("Item-Based Collaborative Filtering: Course Similarity Explorer")
    sel_course = st.selectbox(
        "Select a Course to Inspect Nearest Similar Courses",
        options=sorted(pipeline.courses_clean["course_id"].tolist()),
        format_func=lambda cid: f"{cid} — {course_name_lookup.get(cid, cid)}",
    )
    sim_courses = cf_engine.get_similar_courses(sel_course, top_n=6)
    if sim_courses:
        sim_df = pd.DataFrame(sim_courses, columns=["course_id", "cosine_similarity"]).merge(
            pipeline.courses_clean[["course_id", "course_name", "track", "difficulty"]], on="course_id"
        )
        st.dataframe(sim_df, width="stretch", hide_index=True)
    else:
        st.info("No positively correlated neighbor courses found for this course.")
