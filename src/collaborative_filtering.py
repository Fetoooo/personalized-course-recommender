"""
Collaborative Filtering Module: User-Based CF, Item-Based CF, and SVD Matrix Factorization.

Supports:
- Predicting personalized preference ratings for any existing student OR a custom cold/warm student profile.
- Returning similar courses (Item-CF) and similar peer students (User-CF) for interpretability.
- Offline evaluation with RMSE, MAE, Precision@K, and Recall@K across all CF algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class CFEvaluationRow:
    model: str
    rmse: float
    mae: float
    precision_at_5: float
    recall_at_5: float


class CollaborativeFilteringEngine:
    """Unified User-CF, Item-CF, and SVD recommender on the student-course utility matrix."""

    def __init__(
        self,
        utility_matrix: pd.DataFrame,
        student_features: Optional[pd.DataFrame] = None,
        n_svd_factors: int = 10,
        k_neighbors: int = 20,
    ):
        self.utility = utility_matrix.copy()
        self.student_ids = list(self.utility.index)
        self.course_ids = list(self.utility.columns)
        self.course_idx_map = {c: i for i, c in enumerate(self.course_ids)}
        self.student_idx_map = {s: i for i, s in enumerate(self.student_ids)}
        self.k_neighbors = k_neighbors

        # Global & item/user baselines
        raw_vals = self.utility.values.astype(float)
        self.global_mean = float(np.nanmean(raw_vals)) if np.any(~np.isnan(raw_vals)) else 3.5

        self.user_means = np.array(
            [float(np.nanmean(row)) if np.any(~np.isnan(row)) else self.global_mean for row in raw_vals],
            dtype=float,
        )
        self.item_means = np.array(
            [
                float(np.nanmean(raw_vals[:, j])) if np.any(~np.isnan(raw_vals[:, j])) else self.global_mean
                for j in range(raw_vals.shape[1])
            ],
            dtype=float,
        )

        # Centered matrix (0 for missing entries)
        centered = raw_vals - self.user_means[:, None]
        self.centered_zero = np.where(np.isnan(centered), 0.0, centered)

        # Item-Item Cosine Similarity (on centered ratings)
        self.item_sim = cosine_similarity(self.centered_zero.T)
        np.fill_diagonal(self.item_sim, 0.0)

        # User-User Cosine Similarity (rating similarity + optional behavioral profile similarity)
        rating_user_sim = cosine_similarity(self.centered_zero)

        self.profile_matrix: Optional[np.ndarray] = None
        if student_features is not None and not student_features.empty:
            feat_cols = [
                c
                for c in student_features.columns
                if c.endswith("_z") or c.startswith("interest_") or c.startswith("style_")
            ]
            if feat_cols:
                aligned = student_features.set_index("student_id").reindex(self.student_ids)
                self.profile_cols = feat_cols
                self.profile_matrix = aligned[feat_cols].fillna(0.0).values.astype(float)
                profile_sim = cosine_similarity(self.profile_matrix)
                # Blend rating similarity (70%) + behavioral/interest profile similarity (30%)
                self.user_sim = 0.70 * rating_user_sim + 0.30 * profile_sim
            else:
                self.profile_cols = []
                self.user_sim = rating_user_sim
        else:
            self.profile_cols = []
            self.user_sim = rating_user_sim
        np.fill_diagonal(self.user_sim, 0.0)

        # Truncated SVD Matrix Factorization
        n_comp = max(2, min(n_svd_factors, min(self.centered_zero.shape) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        user_latent = self.svd.fit_transform(self.centered_zero)
        self.svd_reconstructed = user_latent @ self.svd.components_ + self.user_means[:, None]
        self.svd_reconstructed = np.clip(self.svd_reconstructed, 1.0, 5.0)

    def _build_query_vector(
        self,
        course_ratings: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Build raw and mean-centered rating vector for a custom or existing user."""
        raw = np.full(len(self.course_ids), np.nan, dtype=float)
        for cid, r in course_ratings.items():
            if cid in self.course_idx_map:
                raw[self.course_idx_map[cid]] = float(r)
        valid = ~np.isnan(raw)
        u_mean = float(np.mean(raw[valid])) if np.any(valid) else self.global_mean
        centered = np.where(valid, raw - u_mean, 0.0)
        return raw, centered, u_mean

    def predict_for_ratings(
        self,
        course_ratings: Dict[str, float],
        profile_vector: Optional[np.ndarray] = None,
        method: str = "hybrid_cf",
        student_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Predict preference scores (1..5) for all unrated courses given a user's rated courses.
        Supports method in {'item_cf', 'user_cf', 'svd', 'hybrid_cf'}.
        """
        raw, centered, u_mean = self._build_query_vector(course_ratings)
        rated_mask = ~np.isnan(raw)

        # 1. Item-CF prediction
        item_preds = np.full(len(self.course_ids), u_mean, dtype=float)
        if np.any(rated_mask):
            for j in range(len(self.course_ids)):
                if rated_mask[j]:
                    continue
                sims = self.item_sim[j, rated_mask]
                top_idx = np.argsort(np.abs(sims))[::-1][: self.k_neighbors]
                sel_sims = sims[top_idx]
                sel_devs = centered[rated_mask][top_idx]
                denom = np.sum(np.abs(sel_sims))
                if denom > 1e-6:
                    item_preds[j] = u_mean + float(np.dot(sel_sims, sel_devs) / denom)
                else:
                    item_preds[j] = 0.5 * u_mean + 0.5 * self.item_means[j]
        else:
            item_preds = self.item_means.copy()

        # 2. User-CF prediction
        user_preds = np.full(len(self.course_ids), u_mean, dtype=float)
        if np.any(rated_mask):
            rating_sims = cosine_similarity(centered.reshape(1, -1), self.centered_zero)[0]
        else:
            rating_sims = np.zeros(len(self.student_ids), dtype=float)

        if profile_vector is not None and self.profile_matrix is not None:
            prof_sims = cosine_similarity(profile_vector.reshape(1, -1), self.profile_matrix)[0]
            total_user_sims = 0.70 * rating_sims + 0.30 * prof_sims if np.any(rated_mask) else prof_sims
        else:
            total_user_sims = rating_sims

        if student_id and student_id in self.student_idx_map:
            total_user_sims[self.student_idx_map[student_id]] = 0.0

        top_users = np.argsort(total_user_sims)[::-1][: self.k_neighbors]
        for j in range(len(self.course_ids)):
            if rated_mask[j]:
                continue
            u_rated_j = ~np.isnan(self.utility.values[top_users, j])
            if np.any(u_rated_j):
                sel_u = top_users[u_rated_j]
                sel_sims = total_user_sims[sel_u]
                sel_devs = self.centered_zero[sel_u, j]
                denom = np.sum(np.abs(sel_sims))
                if denom > 1e-6:
                    user_preds[j] = u_mean + float(np.dot(sel_sims, sel_devs) / denom)
                else:
                    user_preds[j] = self.item_means[j]
            else:
                user_preds[j] = 0.5 * u_mean + 0.5 * self.item_means[j]

        # 3. SVD prediction (fold-in for arbitrary query vector)
        if student_id and student_id in self.student_idx_map:
            svd_preds = self.svd_reconstructed[self.student_idx_map[student_id]].copy()
        else:
            latent_q = self.svd.transform(centered.reshape(1, -1))
            svd_preds = (latent_q @ self.svd.components_)[0] + u_mean

        item_preds = np.clip(item_preds, 1.0, 5.0)
        user_preds = np.clip(user_preds, 1.0, 5.0)
        svd_preds = np.clip(svd_preds, 1.0, 5.0)

        results: Dict[str, Dict[str, float]] = {}
        for j, cid in enumerate(self.course_ids):
            if rated_mask[j]:
                continue
            if method == "item_cf":
                pred = float(item_preds[j])
            elif method == "user_cf":
                pred = float(user_preds[j])
            elif method == "svd":
                pred = float(svd_preds[j])
            else:  # hybrid_cf blends Item-CF, User-CF, and SVD
                pred = float(0.35 * item_preds[j] + 0.35 * user_preds[j] + 0.30 * svd_preds[j])

            results[cid] = {
                "cf_pred_rating": round(pred, 3),
                "cf_score": round((pred - 1.0) / 4.0, 4),  # normalized 0..1
                "item_cf_pred": round(float(item_preds[j]), 3),
                "user_cf_pred": round(float(user_preds[j]), 3),
                "svd_pred": round(float(svd_preds[j]), 3),
            }
        return results

    def get_similar_courses(self, course_id: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """Return top-N courses most similar to `course_id` by Item-CF cosine similarity."""
        if course_id not in self.course_idx_map:
            return []
        idx = self.course_idx_map[course_id]
        sims = self.item_sim[idx]
        top_idx = np.argsort(sims)[::-1][:top_n]
        return [(self.course_ids[i], round(float(sims[i]), 3)) for i in top_idx if sims[i] > 0]

    def get_similar_students(
        self,
        course_ratings: Dict[str, float],
        profile_vector: Optional[np.ndarray] = None,
        top_n: int = 5,
        exclude_student_id: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-N nearest peer students."""
        _, centered, _ = self._build_query_vector(course_ratings)
        has_ratings = len(course_ratings) > 0
        rating_sims = (
            cosine_similarity(centered.reshape(1, -1), self.centered_zero)[0]
            if has_ratings
            else np.zeros(len(self.student_ids))
        )
        if profile_vector is not None and self.profile_matrix is not None:
            prof_sims = cosine_similarity(profile_vector.reshape(1, -1), self.profile_matrix)[0]
            sims = 0.70 * rating_sims + 0.30 * prof_sims if has_ratings else prof_sims
        else:
            sims = rating_sims

        if exclude_student_id and exclude_student_id in self.student_idx_map:
            sims[self.student_idx_map[exclude_student_id]] = -1.0

        top_idx = np.argsort(sims)[::-1][:top_n]
        return [(self.student_ids[i], round(float(sims[i]), 3)) for i in top_idx if sims[i] > 0]


def evaluate_cf_models(
    utility_matrix: pd.DataFrame,
    student_features: Optional[pd.DataFrame] = None,
    test_ratio: float = 0.2,
    k: int = 5,
    relevant_threshold: float = 3.8,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Hold-out evaluation comparing Item-CF, User-CF, SVD, and Hybrid CF
    using RMSE, MAE, Precision@K, and Recall@K.
    """
    rng = np.random.default_rng(seed)
    train_mat = utility_matrix.copy()
    test_entries: List[Tuple[str, str, float]] = []
    student_test_map: Dict[str, Dict[str, float]] = {}

    for sid in utility_matrix.index:
        row = utility_matrix.loc[sid].dropna()
        if len(row) < 5:
            continue
        n_holdout = max(1, int(round(len(row) * test_ratio)))
        held_courses = rng.choice(row.index.to_numpy(), size=n_holdout, replace=False)
        for cid in held_courses:
            val = float(row[cid])
            train_mat.loc[sid, cid] = np.nan
            test_entries.append((sid, cid, val))
            student_test_map.setdefault(sid, {})[cid] = val

    engine = CollaborativeFilteringEngine(train_mat, student_features=student_features)

    # Precompute predictions per test student
    preds_by_student: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sid in student_test_map:
        obs = train_mat.loc[sid].dropna().to_dict()
        prof_vec = None
        if engine.profile_matrix is not None and sid in engine.student_idx_map:
            prof_vec = engine.profile_matrix[engine.student_idx_map[sid]]
        preds_by_student[sid] = engine.predict_for_ratings(
            obs, profile_vector=prof_vec, method="hybrid_cf", student_id=sid
        )

    model_keys = [
        ("Item-Based CF", "item_cf_pred"),
        ("User-Based CF", "user_cf_pred"),
        ("SVD Matrix Factorization", "svd_pred"),
        ("Hybrid CF Ensemble", "cf_pred_rating"),
    ]

    eval_rows = []
    for label, key in model_keys:
        sq_errs = []
        abs_errs = []
        precisions = []
        recalls = []

        for sid, cid, actual in test_entries:
            pred = preds_by_student[sid].get(cid, {}).get(key, engine.global_mean)
            sq_errs.append((pred - actual) ** 2)
            abs_errs.append(abs(pred - actual))

        for sid, held_dict in student_test_map.items():
            # Rank all unrated courses (held-out + genuinely unseen) and measure Top-K hit rate
            # on relevant held-out courses (>= relevant_threshold)
            all_unrated = list(preds_by_student[sid].keys())
            ranked_unrated = sorted(
                all_unrated,
                key=lambda c: preds_by_student[sid].get(c, {}).get(key, engine.global_mean),
                reverse=True,
            )
            relevant_set = {c for c, r in held_dict.items() if r >= relevant_threshold}
            if not relevant_set:
                continue
            top_k = ranked_unrated[:k]
            hits = sum(1 for c in top_k if c in relevant_set)
            precisions.append(hits / k)
            recalls.append(hits / len(relevant_set))

        eval_rows.append(
            {
                "Model": label,
                "RMSE": round(float(np.sqrt(np.mean(sq_errs))), 4),
                "MAE": round(float(np.mean(abs_errs)), 4),
                f"Precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
                f"Recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
            }
        )

    return pd.DataFrame(eval_rows).sort_values("RMSE").reset_index(drop=True)
