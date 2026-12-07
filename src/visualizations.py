"""
Visualization Module for Exploration (Before Cleaning), Post-Preparation (After Cleaning),
Association Rule Mining, and Collaborative Filtering Evaluation.

Provides both Plotly figures (for the interactive Streamlit UI) and Matplotlib/Seaborn
figures (for the Data Mining Jupyter Notebook and static exports).
"""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

# Consistent color palette
PALETTE = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "accent": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "muted": "#64748B",
}


# =============================================================================
# PLOTLY INTERACTIVE CHARTS (STREAMLIT)
# =============================================================================


def plotly_missing_values_comparison(
    students_raw: pd.DataFrame,
    enrollments_raw: pd.DataFrame,
) -> go.Figure:
    """Bar chart of missing value counts across raw tables before cleaning."""
    s_nulls = students_raw.isna().sum()
    s_nulls = s_nulls[s_nulls > 0]
    e_nulls = enrollments_raw.isna().sum()
    e_nulls = e_nulls[e_nulls > 0]

    df_plot = pd.concat(
        [
            pd.DataFrame({"Column": s_nulls.index, "Missing Count": s_nulls.values, "Table": "Students (Raw)"}),
            pd.DataFrame({"Column": e_nulls.index, "Missing Count": e_nulls.values, "Table": "Enrollments (Raw)"}),
        ],
        ignore_index=True,
    )
    fig = px.bar(
        df_plot,
        x="Column",
        y="Missing Count",
        color="Table",
        title="Exploration Phase (Before Cleaning): Missing Values by Column",
        color_discrete_map={"Students (Raw)": PALETTE["danger"], "Enrollments (Raw)": PALETTE["warning"]},
        text="Missing Count",
    )
    fig.update_layout(xaxis_tickangle=-30, template="plotly_white", height=400)
    return fig


def plotly_outliers_before_after(
    students_raw: pd.DataFrame,
    students_clean: pd.DataFrame,
) -> go.Figure:
    """Side-by-side boxplots comparing raw outliers vs cleaned distributions."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("GPA: Raw vs Cleaned", "Study Hours/Week: Raw vs Cleaned"),
    )
    fig.add_trace(go.Box(y=students_raw["gpa"], name="Raw GPA", marker_color=PALETTE["danger"]), row=1, col=1)
    fig.add_trace(go.Box(y=students_clean["gpa"], name="Clean GPA", marker_color=PALETTE["success"]), row=1, col=1)

    fig.add_trace(
        go.Box(y=students_raw["study_hours_per_week"], name="Raw Hours", marker_color=PALETTE["danger"]),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Box(y=students_clean["study_hours_per_week"], name="Clean Hours", marker_color=PALETTE["success"]),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Outlier & Invalid Value Removal (Before vs After Cleaning)",
        template="plotly_white",
        height=400,
        showlegend=False,
    )
    return fig


def plotly_categorical_normalization(
    students_raw: pd.DataFrame,
    students_clean: pd.DataFrame,
) -> go.Figure:
    """Show messy raw learning_style categories consolidated into 4 clean categories."""
    raw_counts = students_raw["learning_style"].fillna("Missing/NaN").value_counts().reset_index()
    raw_counts.columns = ["Label", "Count"]
    raw_counts["Stage"] = "Before Cleaning (Raw)"

    clean_counts = students_clean["learning_style"].value_counts().reset_index()
    clean_counts.columns = ["Label", "Count"]
    clean_counts["Stage"] = "After Cleaning (Standardized)"

    combined = pd.concat([raw_counts, clean_counts], ignore_index=True)
    fig = px.bar(
        combined,
        x="Label",
        y="Count",
        color="Stage",
        facet_col="Stage",
        title="Categorical Typo & Casing Normalization: Learning Style",
        color_discrete_map={
            "Before Cleaning (Raw)": PALETTE["warning"],
            "After Cleaning (Standardized)": PALETTE["primary"],
        },
    )
    fig.update_xaxes(matches=None, tickangle=-35)
    fig.update_layout(template="plotly_white", height=400, showlegend=False)
    return fig


def plotly_scaling_comparison(students_features: pd.DataFrame, feature: str = "engagement_index") -> go.Figure:
    """Compare raw cleaned scale vs StandardScaler (Z-score) vs MinMaxScaler (0-1)."""
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            f"Cleaned {feature}",
            f"StandardScaler ({feature}_z)",
            f"MinMaxScaler ({feature}_norm)",
        ),
    )
    fig.add_trace(
        go.Histogram(x=students_features[feature], nbinsx=25, marker_color=PALETTE["primary"], name="Cleaned"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=students_features[f"{feature}_z"], nbinsx=25, marker_color=PALETTE["secondary"], name="Z-score"
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=students_features[f"{feature}_norm"], nbinsx=25, marker_color=PALETTE["success"], name="Min-Max"
        ),
        row=1,
        col=3,
    )
    fig.update_layout(
        title=f"Feature Engineering & Scaling Comparison: {feature}",
        template="plotly_white",
        height=380,
        showlegend=False,
    )
    return fig


def plotly_feature_correlation_heatmap(students_features: pd.DataFrame) -> go.Figure:
    """Correlation heatmap of cleaned & engineered student behavioral/academic features."""
    cols = [
        "gpa",
        "study_hours_per_week",
        "video_completion_pct",
        "quiz_avg_score",
        "attendance_rate",
        "engagement_index",
        "learning_efficiency",
        "completed_courses_count",
        "avg_course_grade",
        "avg_satisfaction",
    ]
    corr = students_features[cols].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="After Preparation: Correlation Heatmap of Engineered Student Features",
    )
    fig.update_layout(template="plotly_white", height=520)
    return fig


def plotly_track_performance(courses_clean: pd.DataFrame, enrollments_clean: pd.DataFrame) -> go.Figure:
    """Course enrollment volume and average grade across tracks and difficulties."""
    merged = enrollments_clean.merge(courses_clean[["course_id", "track", "difficulty"]], on="course_id", how="left")
    summary = (
        merged.groupby(["track", "difficulty"])
        .agg(enrollments=("course_id", "count"), avg_grade=("grade_score", "mean"))
        .reset_index()
    )
    fig = px.bar(
        summary,
        x="track",
        y="enrollments",
        color="difficulty",
        barmode="group",
        hover_data={"avg_grade": ":.1f"},
        title="After Preparation: Enrollment Volume by Track & Difficulty",
        color_discrete_map={
            "Beginner": PALETTE["success"],
            "Intermediate": PALETTE["primary"],
            "Advanced": PALETTE["secondary"],
        },
    )
    fig.update_layout(template="plotly_white", height=420)
    return fig


def plotly_association_rules_scatter(rules_df: pd.DataFrame, title_suffix: str = "FP-Growth") -> go.Figure:
    """Scatter plot of Support vs Confidence colored by Lift."""
    if rules_df.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No rules found for current thresholds ({title_suffix})")
        return fig

    plot_df = rules_df.head(150).copy()
    plot_df["rule_label"] = plot_df["antecedents_str"] + " -> " + plot_df["consequents_str"]
    fig = px.scatter(
        plot_df,
        x="support",
        y="confidence",
        color="lift",
        size="lift",
        hover_name="rule_label",
        hover_data={"support": ":.3f", "confidence": ":.3f", "lift": ":.3f"},
        color_continuous_scale="Viridis",
        title=f"Association Rules ({title_suffix}): Support vs Confidence (colored by Lift)",
    )
    fig.update_layout(template="plotly_white", height=450)
    return fig


def plotly_rule_network(G: nx.DiGraph, courses_clean: pd.DataFrame) -> go.Figure:
    """Interactive Plotly network graph of top course association rules."""
    if G.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(title="No association rule edges to display")
        return fig

    pos = nx.spring_layout(G, seed=42, k=1.2)
    track_map = dict(zip(courses_clean["course_id"], courses_clean["track"]))
    name_map = dict(zip(courses_clean["course_id"], courses_clean["course_name"]))

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.2, color="#94A3B8"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_color = [], [], [], []
    tracks = sorted(set(track_map.values()))
    track_colors = px.colors.qualitative.Set2
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        trk = track_map.get(node, "Other")
        node_text.append(f"{node}: {name_map.get(node, node)}<br>Track: {trk}<br>Degree: {G.degree(node)}")
        node_color.append(track_colors[tracks.index(trk) % len(track_colors)] if trk in tracks else "#64748B")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=18, color=node_color, line=dict(width=1.5, color="#1E293B")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="Course Association Rule Network (Top Co-Completion Links)",
        showlegend=False,
        hovermode="closest",
        template="plotly_white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500,
    )
    return fig


def plotly_cf_evaluation(eval_df: pd.DataFrame) -> go.Figure:
    """Grouped comparison of Collaborative Filtering algorithms (RMSE/MAE & Precision/Recall)."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Prediction Error (Lower is Better)", "Ranking Quality @5 (Higher is Better)"),
    )
    fig.add_trace(
        go.Bar(name="RMSE", x=eval_df["Model"], y=eval_df["RMSE"], marker_color=PALETTE["danger"]),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="MAE", x=eval_df["Model"], y=eval_df["MAE"], marker_color=PALETTE["warning"]),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Precision@5", x=eval_df["Model"], y=eval_df["Precision@5"], marker_color=PALETTE["primary"]),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="Recall@5", x=eval_df["Model"], y=eval_df["Recall@5"], marker_color=PALETTE["success"]),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Collaborative Filtering Benchmark Evaluation",
        barmode="group",
        template="plotly_white",
        height=420,
    )
    return fig


# =============================================================================
# MATPLOTLIB / SEABORN CHARTS (JUPYTER NOTEBOOK)
# =============================================================================


def mpl_before_cleaning_eda(
    students_raw: pd.DataFrame,
    enrollments_raw: pd.DataFrame,
) -> plt.Figure:
    """4-panel Matplotlib exploration figure BEFORE cleaning."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Null counts in raw students & enrollments
    s_null = students_raw.isna().sum()
    e_null = enrollments_raw.isna().sum()
    null_series = pd.concat([s_null[s_null > 0].add_prefix("stud."), e_null[e_null > 0].add_prefix("enr.")])
    null_series.sort_values().plot(kind="barh", ax=axes[0, 0], color="#EF4444")
    axes[0, 0].set_title("Raw Null Values Across Tables (Before Cleaning)")
    axes[0, 0].set_xlabel("Missing Count")

    # 2. Raw GPA boxplot showing out-of-range outliers
    sns.boxplot(x=students_raw["gpa"].dropna(), ax=axes[0, 1], color="#F59E0B")
    axes[0, 1].axvline(0.0, color="red", linestyle="--", label="Valid Min (0.0)")
    axes[0, 1].axvline(4.0, color="red", linestyle="--", label="Valid Max (4.0)")
    axes[0, 1].set_title("Raw GPA Distribution with Invalid Outliers")
    axes[0, 1].legend()

    # 3. Raw Study Hours boxplot
    sns.boxplot(x=students_raw["study_hours_per_week"].dropna(), ax=axes[1, 0], color="#F97316")
    axes[1, 0].axvline(0.0, color="red", linestyle="--")
    axes[1, 0].axvline(60.0, color="red", linestyle="--")
    axes[1, 0].set_title("Raw Study Hours/Week with Negative & Extreme Outliers")

    # 4. Raw dirty learning_style variants
    students_raw["learning_style"].fillna("Missing").value_counts().plot(
        kind="bar", ax=axes[1, 1], color="#8B5CF6"
    )
    axes[1, 1].set_title("Raw 'learning_style' Typos & Casing Variants")
    axes[1, 1].tick_params(axis="x", rotation=40)

    plt.tight_layout()
    return fig


def mpl_after_preparation_eda(
    students_features: pd.DataFrame,
    courses_clean: pd.DataFrame,
    enrollments_clean: pd.DataFrame,
) -> plt.Figure:
    """4-panel Matplotlib figure AFTER cleaning, feature engineering, and scaling."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Clean GPA & Engagement distributions
    sns.histplot(students_features["gpa"], kde=True, ax=axes[0, 0], color="#10B981")
    axes[0, 0].set_title("Cleaned GPA Distribution (0.0 - 4.0)")

    # 2. Scaling comparison: raw vs StandardScaler vs MinMaxScaler
    sns.kdeplot(students_features["engagement_index_z"], ax=axes[0, 1], label="StandardScaler (Z)", color="#2563EB")
    sns.kdeplot(students_features["engagement_index_norm"], ax=axes[0, 1], label="MinMaxScaler (0-1)", color="#7C3AED")
    axes[0, 1].set_title("Engineered 'engagement_index' After Scaling")
    axes[0, 1].legend()

    # 3. Correlation heatmap
    corr_cols = [
        "gpa",
        "study_hours_per_week",
        "engagement_index",
        "learning_efficiency",
        "avg_course_grade",
        "completed_courses_count",
    ]
    sns.heatmap(students_features[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0])
    axes[1, 0].set_title("Feature Correlation Matrix (After Preparation)")

    # 4. Average grade by track
    merged = enrollments_clean.merge(courses_clean[["course_id", "track"]], on="course_id", how="left")
    sns.boxplot(data=merged, x="track", y="grade_score", ax=axes[1, 1], palette="Set2", hue="track", legend=False)
    axes[1, 1].set_title("Cleaned Grade Distribution by Track")
    axes[1, 1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    return fig
