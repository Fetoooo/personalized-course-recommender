"""
Hybrid Personalized Course Recommender & Multi-Semester Learning Path Generator.

Combines:
1. Association Rule Mining (Apriori / FP-Growth)
2. Collaborative Filtering (User-CF + Item-CF + SVD)
3. Student Profile & Learning-Behavior Alignment (GPA, interests, engagement, study capacity)
4. Prerequisite DAG validation & Multi-Semester Learning Path optimization
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.association_mining import recommend_from_association_rules
from src.collaborative_filtering import CollaborativeFilteringEngine


@dataclass
class StudentProfile:
    student_id: str
    completed_courses: List[str]
    course_grades: Dict[str, float]  # 0..100 score
    gpa: float
    interests: List[str]
    study_hours_per_week: float
    video_completion_pct: float
    quiz_avg_score: float
    attendance_rate: float
    forum_posts: int
    learning_style: str


class HybridCourseRecommender:
    """Recommends personalized next courses and prerequisite-valid learning paths."""

    def __init__(
        self,
        courses_clean: pd.DataFrame,
        students_features: pd.DataFrame,
        enrollments_clean: pd.DataFrame,
        cf_engine: CollaborativeFilteringEngine,
        rules_df: pd.DataFrame,
    ):
        self.courses = courses_clean.copy()
        self.course_map = self.courses.set_index("course_id").to_dict(orient="index")
        self.students_features = students_features.copy()
        self.enrollments = enrollments_clean.copy()
        self.cf_engine = cf_engine
        self.rules_df = rules_df

        # Precompute feature means/stds for constructing custom student profile vectors
        self.scale_cols = [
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
        self.col_stats = {
            col: (
                float(self.students_features[col].mean()),
                max(float(self.students_features[col].std()), 1e-6),
            )
            for col in self.scale_cols
        }

        # Precompute reverse prerequisite graph (how many advanced courses each course unlocks)
        self.unlock_counts: Dict[str, int] = {cid: 0 for cid in self.course_map}
        for cid, info in self.course_map.items():
            for pre in info.get("prereq_list", []):
                if pre in self.unlock_counts:
                    self.unlock_counts[pre] += 1

    def get_existing_student_profile(self, student_id: str) -> StudentProfile:
        """Build a StudentProfile object from cleaned dataset tables."""
        row = self.students_features.loc[self.students_features["student_id"] == student_id].iloc[0]
        stud_enr = self.enrollments[self.enrollments["student_id"] == student_id]
        completed = stud_enr[stud_enr["completion_status"] == "Completed"]["course_id"].tolist()
        grades = dict(zip(stud_enr["course_id"], stud_enr["grade_score"]))
        interests = [x.strip() for x in str(row["interests"]).split(";") if x.strip()]

        return StudentProfile(
            student_id=student_id,
            completed_courses=completed,
            course_grades=grades,
            gpa=float(row["gpa"]),
            interests=interests,
            study_hours_per_week=float(row["study_hours_per_week"]),
            video_completion_pct=float(row["video_completion_pct"]),
            quiz_avg_score=float(row["quiz_avg_score"]),
            attendance_rate=float(row["attendance_rate"]),
            forum_posts=int(row["forum_posts"]),
            learning_style=str(row["learning_style"]),
        )

    def _build_profile_vector(self, profile: StudentProfile) -> Optional[np.ndarray]:
        if not self.cf_engine.profile_cols:
            return None

        engagement = (
            0.35 * profile.video_completion_pct
            + 0.30 * profile.quiz_avg_score
            + 0.25 * profile.attendance_rate
            + 0.10 * min(profile.forum_posts * 4.0, 100.0)
        )
        avg_grade = (
            float(np.mean(list(profile.course_grades.values())))
            if profile.course_grades
            else (profile.gpa * 22.0 + 12.0)
        )
        efficiency = avg_grade / (profile.study_hours_per_week + 1.0)

        raw_map = {
            "gpa": profile.gpa,
            "study_hours_per_week": profile.study_hours_per_week,
            "video_completion_pct": profile.video_completion_pct,
            "quiz_avg_score": profile.quiz_avg_score,
            "forum_posts": float(profile.forum_posts),
            "attendance_rate": profile.attendance_rate,
            "engagement_index": engagement,
            "learning_efficiency": efficiency,
            "avg_course_grade": avg_grade,
        }

        vec = []
        for col in self.cf_engine.profile_cols:
            if col.endswith("_z"):
                base = col[:-2]
                mean, std = self.col_stats.get(base, (0.0, 1.0))
                vec.append((raw_map.get(base, mean) - mean) / std)
            elif col.startswith("interest_"):
                track = col[len("interest_") :]
                vec.append(1.0 if track in profile.interests else 0.0)
            elif col.startswith("style_"):
                style = col[len("style_") :]
                vec.append(1.0 if style == profile.learning_style else 0.0)
            else:
                vec.append(0.0)
        return np.array(vec, dtype=float)

    def _compute_profile_fit(
        self,
        course_info: Dict,
        profile: StudentProfile,
    ) -> Tuple[float, List[str]]:
        """Compute content + learning-behavior alignment score (0..1) and reasons."""
        reasons = []
        track = course_info["track"]
        diff_lvl = int(course_info["difficulty_level"])
        weekly_hrs = float(course_info["expected_weekly_hours"])

        # 1. Interest / Track alignment (0..0.50)
        primary = profile.interests[0] if profile.interests else ""
        secondary = profile.interests[1] if len(profile.interests) > 1 else ""
        if track == primary:
            interest_score = 0.50
            reasons.append(f"Primary interest match ({track})")
        elif track == secondary:
            interest_score = 0.36
            reasons.append(f"Secondary interest match ({track})")
        elif track == "Core CS":
            interest_score = 0.28
            reasons.append("Core CS foundation")
        else:
            interest_score = 0.10

        # 2. Readiness: GPA & Engagement vs Difficulty (0..0.32)
        engagement = (
            0.35 * profile.video_completion_pct
            + 0.30 * profile.quiz_avg_score
            + 0.25 * profile.attendance_rate
            + 0.10 * min(profile.forum_posts * 4.0, 100.0)
        )
        readiness = 0.6 * (profile.gpa / 4.0) + 0.4 * (engagement / 100.0)
        ideal_readiness = {1: 0.45, 2: 0.65, 3: 0.82}[diff_lvl]
        gap = abs(readiness - ideal_readiness)
        if readiness >= ideal_readiness - 0.08:
            readiness_score = max(0.14, 0.32 - gap * 0.35)
            if diff_lvl == 3 and readiness >= 0.72:
                reasons.append("Strong GPA & engagement for Advanced level")
        else:
            readiness_score = max(0.04, 0.22 - gap * 0.5)

        # 3. Workload capacity fit (0..0.18)
        if profile.study_hours_per_week >= weekly_hrs * 1.4:
            workload_score = 0.18
        elif profile.study_hours_per_week >= weekly_hrs:
            workload_score = 0.14
        else:
            workload_score = 0.07

        return round(min(1.0, interest_score + readiness_score + workload_score), 4), reasons

    def recommend_courses(
        self,
        profile: StudentProfile,
        top_n: int = 8,
        only_eligible: bool = True,
        cf_method: str = "hybrid_cf",
        weights: Tuple[float, float, float] = (0.30, 0.40, 0.30),
        custom_rules_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Recommend top-N courses for a student profile.
        `weights`: (association_rule_weight, collaborative_filtering_weight, profile_fit_weight).
        """
        completed_set: Set[str] = set(profile.completed_courses)
        rules = custom_rules_df if custom_rules_df is not None else self.rules_df

        # Build 1..5 preference ratings dict from student's grades
        pref_ratings: Dict[str, float] = {}
        for cid in completed_set:
            g = profile.course_grades.get(cid, profile.gpa * 22.0 + 12.0)
            pref_ratings[cid] = float(np.clip(0.6 * (g / 20.0) + 0.4 * (3.0 + (g - 70.0) / 25.0), 1.0, 5.0))

        # 1. Association Rule Scores
        rule_scores = recommend_from_association_rules(completed_set, rules)

        # 2. Collaborative Filtering Scores
        prof_vec = self._build_profile_vector(profile)
        known_sid = (
            profile.student_id
            if profile.student_id in self.cf_engine.student_idx_map
            else None
        )
        cf_scores = self.cf_engine.predict_for_ratings(
            pref_ratings,
            profile_vector=prof_vec,
            method=cf_method,
            student_id=known_sid,
        )

        # Adaptive weights if cold start (no completed courses -> rule_score unavailable)
        w_rule, w_cf, w_prof = weights
        if not completed_set or not rule_scores:
            w_rule = 0.0
            total = w_cf + w_prof
            w_cf = w_cf / total if total > 0 else 0.5
            w_prof = w_prof / total if total > 0 else 0.5

        rows = []
        for cid, info in self.course_map.items():
            if cid in completed_set:
                continue

            prereqs = info.get("prereq_list", [])
            missing_prereqs = [p for p in prereqs if p not in completed_set]
            prereqs_met = len(missing_prereqs) == 0
            if only_eligible and not prereqs_met:
                continue

            r_info = rule_scores.get(cid, {})
            r_score = r_info.get("rule_score", 0.0)

            c_info = cf_scores.get(cid, {})
            c_score = c_info.get("cf_score", 0.5)
            pred_rating = c_info.get("cf_pred_rating", 3.5)

            p_score, p_reasons = self._compute_profile_fit(info, profile)

            hybrid_raw = w_rule * r_score + w_cf * c_score + w_prof * p_score
            if not prereqs_met:
                hybrid_raw *= 0.72  # Readiness penalty if prerequisites not met

            explanation_parts = []
            if "explanation" in r_info:
                explanation_parts.append(r_info["explanation"])
            explanation_parts.append(f"CF predicted rating: {pred_rating:.2f}/5.0")
            explanation_parts.extend(p_reasons)
            if prereqs_met:
                explanation_parts.append("Prerequisites satisfied")
            else:
                explanation_parts.append(f"Missing prereqs: {', '.join(missing_prereqs)}")

            rows.append(
                {
                    "course_id": cid,
                    "course_name": info["course_name"],
                    "track": info["track"],
                    "difficulty": info["difficulty"],
                    "credits": int(info["credits"]),
                    "weekly_hours": float(info["expected_weekly_hours"]),
                    "prereqs_met": prereqs_met,
                    "missing_prereqs": ", ".join(missing_prereqs) if missing_prereqs else "None",
                    "match_score": round(hybrid_raw * 100.0, 1),
                    "rule_score": round(r_score * 100.0, 1),
                    "cf_score": round(c_score * 100.0, 1),
                    "cf_pred_rating": pred_rating,
                    "profile_score": round(p_score * 100.0, 1),
                    "unlocks_count": self.unlock_counts.get(cid, 0),
                    "why_recommended": " • ".join(explanation_parts),
                }
            )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values(["match_score", "cf_pred_rating"], ascending=False).head(top_n)
        return df.reset_index(drop=True)

    def generate_learning_path(
        self,
        profile: StudentProfile,
        n_semesters: int = 3,
        courses_per_semester: int = 3,
        max_weekly_hours: Optional[float] = None,
        target_track: Optional[str] = None,
    ) -> List[Dict]:
        """
        Build a personalized, prerequisite-valid multi-semester learning path.
        Each semester respects prerequisite ordering and weekly study capacity.
        """
        budget_hours = max_weekly_hours if max_weekly_hours is not None else max(15.0, profile.study_hours_per_week * 1.25)
        sim_completed = list(profile.completed_courses)
        sim_grades = dict(profile.course_grades)
        roadmap = []

        # Boost primary interest temporarily if user selected a specific target track
        effective_interests = list(profile.interests)
        if target_track and target_track not in effective_interests:
            effective_interests = [target_track] + effective_interests
        elif target_track and effective_interests and effective_interests[0] != target_track:
            effective_interests = [target_track] + [t for t in effective_interests if t != target_track]

        for sem_idx in range(1, n_semesters + 1):
            sim_profile = StudentProfile(
                student_id=profile.student_id,
                completed_courses=sim_completed,
                course_grades=sim_grades,
                gpa=profile.gpa,
                interests=effective_interests,
                study_hours_per_week=profile.study_hours_per_week,
                video_completion_pct=profile.video_completion_pct,
                quiz_avg_score=profile.quiz_avg_score,
                attendance_rate=profile.attendance_rate,
                forum_posts=profile.forum_posts,
                learning_style=profile.learning_style,
            )
            recs = self.recommend_courses(sim_profile, top_n=12, only_eligible=True)
            if recs.empty:
                break

            # Add small prerequisite-unlock bonus so gateway courses appear early in the path
            recs = recs.copy()
            recs["path_priority"] = recs["match_score"] + recs["unlocks_count"] * 2.5
            if target_track:
                recs["path_priority"] += np.where(recs["track"] == target_track, 8.0, 0.0)
            recs = recs.sort_values("path_priority", ascending=False)

            chosen = []
            used_hours = 0.0
            for _, row in recs.iterrows():
                if len(chosen) >= courses_per_semester:
                    break
                hrs = float(row["weekly_hours"])
                if chosen and (used_hours + hrs > budget_hours):
                    continue
                chosen.append(row.to_dict())
                used_hours += hrs
                sim_completed.append(row["course_id"])
                # Assume projected grade based on CF predicted rating
                sim_grades[row["course_id"]] = float(np.clip(row["cf_pred_rating"] * 20.0, 68.0, 96.0))

            if not chosen:
                break

            roadmap.append(
                {
                    "semester_label": f"Recommended Term {sem_idx}",
                    "courses": chosen,
                    "total_credits": sum(int(c["credits"]) for c in chosen),
                    "total_weekly_hours": round(used_hours, 1),
                }
            )

        return roadmap
