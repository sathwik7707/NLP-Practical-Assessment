"""C4: Document ranking, semantic + skill-match score fusion, IR metrics, and error analysis."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def precision_at_k(labels_sorted: np.ndarray, k: int) -> float:
    if k <= 0 or len(labels_sorted) == 0:
        return 0.0
    topk = labels_sorted[:k]
    return float(np.sum(topk) / k)


def recall_at_k(labels_sorted: np.ndarray, k: int) -> float:
    total_pos = int(np.sum(labels_sorted))
    if total_pos == 0:
        return 0.0
    return float(np.sum(labels_sorted[:k]) / total_pos)


def average_precision(labels_sorted: np.ndarray) -> float:
    total_pos = int(np.sum(labels_sorted))
    if total_pos == 0:
        return 0.0
    hits = 0
    precisions = []
    for idx, rel in enumerate(labels_sorted, start=1):
        if rel == 1:
            hits += 1
            precisions.append(hits / idx)
    return float(np.sum(precisions) / total_pos)


def ndcg_at_k(labels_sorted: np.ndarray, k: int = 10) -> float:
    topk = labels_sorted[:k]
    dcg = float(np.sum([rel / np.log2(idx + 2) for idx, rel in enumerate(topk)]))
    ideal = np.sort(labels_sorted)[::-1][:k]
    idcg = float(np.sum([rel / np.log2(idx + 2) for idx, rel in enumerate(ideal)]))
    return (dcg / idcg) if idcg > 0 else 0.0


def reciprocal_rank(labels_sorted: np.ndarray) -> float:
    for idx, rel in enumerate(labels_sorted, start=1):
        if rel == 1:
            return float(1.0 / idx)
    return 0.0


def evaluate_ranking(df: pd.DataFrame, score_col: str) -> Dict[str, float]:
    """Compute macro-averaged IR metrics across all JDs in df."""
    p5_list, p10_list, r5_list, r10_list, map_list, ndcg_list, mrr_list = (
        [], [], [], [], [], [], []
    )
    for _, grp in df.groupby("jd_id"):
        grp_sorted = grp.sort_values(score_col, ascending=False)
        rels = grp_sorted["label"].values
        p5_list.append(precision_at_k(rels, 5))
        p10_list.append(precision_at_k(rels, 10))
        r5_list.append(recall_at_k(rels, 5))
        r10_list.append(recall_at_k(rels, 10))
        map_list.append(average_precision(rels))
        ndcg_list.append(ndcg_at_k(rels, 10))
        mrr_list.append(reciprocal_rank(rels))

    return {
        "P@5": float(np.mean(p5_list)),
        "P@10": float(np.mean(p10_list)),
        "R@5": float(np.mean(r5_list)),
        "R@10": float(np.mean(r10_list)),
        "MAP": float(np.mean(map_list)),
        "NDCG@10": float(np.mean(ndcg_list)),
        "MRR": float(np.mean(mrr_list)),
    }


def tune_fusion_weight(
    val_df: pd.DataFrame,
    sem_col: str,
    skill_col: str = "skill_match_score",
) -> Tuple[float, List[Dict[str, float]]]:
    """Grid-search linear fusion weight alpha in [0, 1] on the validation set."""
    best_alpha = 0.5
    best_ndcg = -1.0
    best_map = -1.0
    history = []

    for alpha in np.round(np.linspace(0.0, 1.0, 11), 2):
        tmp = val_df.copy()
        tmp["fused_tmp"] = alpha * tmp[sem_col] + (1.0 - alpha) * tmp[skill_col]
        metrics = evaluate_ranking(tmp, "fused_tmp")
        metrics["alpha"] = float(alpha)
        history.append(metrics)
        if (metrics["NDCG@10"] > best_ndcg) or (
            np.isclose(metrics["NDCG@10"], best_ndcg) and metrics["MAP"] > best_map
        ):
            best_ndcg = metrics["NDCG@10"]
            best_map = metrics["MAP"]
            best_alpha = float(alpha)

    return best_alpha, history


def topk_error_analysis(
    df: pd.DataFrame,
    score_col: str,
    jd_ids: List[str],
    k: int = 10,
) -> Dict[str, List[Dict]]:
    """Inspect top-k ranked CVs for selected JDs and diagnose any false positives."""
    analysis: Dict[str, List[Dict]] = {}
    for jid in jd_ids:
        sub = df[df["jd_id"] == jid].sort_values(score_col, ascending=False).head(k)
        entries = []
        for rank_idx, (_, row) in enumerate(sub.iterrows(), start=1):
            cause = "correct_match"
            if row["label"] == 0:
                if row["skill_match_score"] >= row.get("sem_score", 0.0):
                    cause = "C3_skill_overlap (shared cross-family skills)"
                else:
                    cause = "C2_semantic_overlap (shared generic role/domain vocabulary)"
            entries.append({
                "rank": rank_idx,
                "candidate_id": row["candidate_id"],
                "cv_family": row["cv_family"],
                "jd_family": row["jd_family"],
                "label": int(row["label"]),
                "final_score": round(float(row[score_col]), 4),
                "sem_score": round(float(row.get("sem_score", 0.0)), 4),
                "skill_score": round(float(row["skill_match_score"]), 4),
                "cause": cause,
            })
        analysis[jid] = entries
    return analysis
