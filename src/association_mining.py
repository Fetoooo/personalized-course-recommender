"""
Association Rule Mining Module: Apriori & FP-Growth.

Mines frequent course co-completion patterns and association rules from the
student course transaction basket matrix, compares Apriori vs FP-Growth performance,
and generates explainable rule-based course recommendations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth


@dataclass
class AssociationMiningResult:
    apriori_itemsets: pd.DataFrame
    fpgrowth_itemsets: pd.DataFrame
    apriori_rules: pd.DataFrame
    fpgrowth_rules: pd.DataFrame
    benchmark: pd.DataFrame


def _format_rule_df(rules: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable antecedent/consequent string columns and clean metrics."""
    if rules.empty:
        return pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "antecedents_str",
                "consequents_str",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
                "antecedent_len",
                "consequent_len",
            ]
        )
    df = rules.copy()
    df["antecedents_str"] = df["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    df["consequents_str"] = df["consequents"].apply(lambda s: ", ".join(sorted(s)))
    df["antecedent_len"] = df["antecedents"].apply(len)
    df["consequent_len"] = df["consequents"].apply(len)
    df = df.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    return df


def mine_course_associations(
    basket_matrix: pd.DataFrame,
    min_support: float = 0.08,
    min_confidence: float = 0.55,
    min_lift: float = 1.15,
    max_len: int = 3,
) -> AssociationMiningResult:
    """
    Run both Apriori and FP-Growth on the binary course completion matrix
    and benchmark runtime + discovered rule statistics.
    """
    basket_bool = basket_matrix.astype(bool)

    # 1. Apriori
    t0 = time.perf_counter()
    apr_itemsets = apriori(basket_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    apr_time_ms = (time.perf_counter() - t0) * 1000.0

    # 2. FP-Growth
    t1 = time.perf_counter()
    fp_itemsets = fpgrowth(basket_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    fp_time_ms = (time.perf_counter() - t1) * 1000.0

    def _extract_rules(itemsets: pd.DataFrame) -> pd.DataFrame:
        if itemsets.empty:
            return _format_rule_df(pd.DataFrame())
        rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
        if rules.empty:
            return _format_rule_df(pd.DataFrame())
        rules = rules[rules["lift"] >= min_lift].copy()
        return _format_rule_df(rules)

    apr_rules = _extract_rules(apr_itemsets)
    fp_rules = _extract_rules(fp_itemsets)

    benchmark = pd.DataFrame(
        [
            {
                "Algorithm": "Apriori",
                "Runtime (ms)": round(apr_time_ms, 2),
                "Frequent Itemsets": int(len(apr_itemsets)),
                "Rules Discovered": int(len(apr_rules)),
                "Avg Confidence": round(float(apr_rules["confidence"].mean()), 4) if not apr_rules.empty else 0.0,
                "Avg Lift": round(float(apr_rules["lift"].mean()), 4) if not apr_rules.empty else 0.0,
                "Max Lift": round(float(apr_rules["lift"].max()), 4) if not apr_rules.empty else 0.0,
            },
            {
                "Algorithm": "FP-Growth",
                "Runtime (ms)": round(fp_time_ms, 2),
                "Frequent Itemsets": int(len(fp_itemsets)),
                "Rules Discovered": int(len(fp_rules)),
                "Avg Confidence": round(float(fp_rules["confidence"].mean()), 4) if not fp_rules.empty else 0.0,
                "Avg Lift": round(float(fp_rules["lift"].mean()), 4) if not fp_rules.empty else 0.0,
                "Max Lift": round(float(fp_rules["lift"].max()), 4) if not fp_rules.empty else 0.0,
            },
        ]
    )

    return AssociationMiningResult(
        apriori_itemsets=apr_itemsets,
        fpgrowth_itemsets=fp_itemsets,
        apriori_rules=apr_rules,
        fpgrowth_rules=fp_rules,
        benchmark=benchmark,
    )


def recommend_from_association_rules(
    completed_courses: Iterable[str],
    rules_df: pd.DataFrame,
    candidate_course_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Dict]:
    """
    Score uncompleted candidate courses using matched association rules where
    antecedents ⊆ completed_courses.

    Returns a dict keyed by course_id with:
      - rule_score (normalized 0..1)
      - best_confidence, best_lift, best_support
      - matched_rule_count
      - explanation string
    """
    completed_set: Set[str] = set(completed_courses)
    if rules_df.empty or not completed_set:
        return {}

    # Focus on single-consequent rules for clean course-level scoring
    single_rules = rules_df[rules_df["consequent_len"] == 1].copy()
    if single_rules.empty:
        single_rules = rules_df.copy()

    candidates_allowed = set(candidate_course_ids) if candidate_course_ids is not None else None
    per_course: Dict[str, List[Dict]] = {}

    for _, row in single_rules.iterrows():
        ants = set(row["antecedents"])
        if not ants.issubset(completed_set):
            continue
        for target in row["consequents"]:
            if target in completed_set:
                continue
            if candidates_allowed is not None and target not in candidates_allowed:
                continue
            per_course.setdefault(target, []).append(
                {
                    "antecedents": row["antecedents_str"],
                    "confidence": float(row["confidence"]),
                    "lift": float(row["lift"]),
                    "support": float(row["support"]),
                    "raw_strength": float(row["confidence"]) * min(float(row["lift"]), 4.0),
                }
            )

    if not per_course:
        return {}

    max_strength = max(
        max(item["raw_strength"] for item in matches) for matches in per_course.values()
    )
    max_strength = max(max_strength, 1e-6)

    results: Dict[str, Dict] = {}
    for cid, matches in per_course.items():
        best = max(matches, key=lambda m: m["raw_strength"])
        norm_score = min(1.0, best["raw_strength"] / max_strength)
        results[cid] = {
            "rule_score": round(norm_score, 4),
            "best_confidence": round(best["confidence"], 3),
            "best_lift": round(best["lift"], 3),
            "best_support": round(best["support"], 3),
            "matched_rule_count": len(matches),
            "explanation": (
                f"Rule [{best['antecedents']}] -> {cid} "
                f"(conf={best['confidence']:.0%}, lift={best['lift']:.2f})"
            ),
        }

    return results


def build_rule_network(rules_df: pd.DataFrame, top_n: int = 35) -> nx.DiGraph:
    """Build a directed graph from top single-consequent association rules."""
    G = nx.DiGraph()
    if rules_df.empty:
        return G
    sub = rules_df[rules_df["consequent_len"] == 1].head(top_n)
    for _, row in sub.iterrows():
        target = next(iter(row["consequents"]))
        for src in row["antecedents"]:
            if G.has_edge(src, target):
                if row["lift"] > G[src][target]["lift"]:
                    G[src][target].update(
                        confidence=float(row["confidence"]),
                        lift=float(row["lift"]),
                        support=float(row["support"]),
                    )
            else:
                G.add_edge(
                    src,
                    target,
                    confidence=float(row["confidence"]),
                    lift=float(row["lift"]),
                    support=float(row["support"]),
                )
    return G
