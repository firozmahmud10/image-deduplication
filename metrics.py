"""
Evaluation Metrics
===================
Implements all metrics used in the paper:
  - Precision & Recall
  - F1-Score
  - ROC (TPR / FPR)
  - MAP  (Mean Average Precision)
  - NDCG (Normalised Discounted Cumulative Gain)
  - Jaccard Similarity Index
  - Runtime measurement utilities

References:
    Manning et al. (2008). Introduction to Information Retrieval.
    Järvelin & Kekäläinen (2002). Cumulated gain-based evaluation of IR.
    Fawcett (2006). An Introduction to ROC Analysis.
"""

from __future__ import annotations

import time
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve


# ---------------------------------------------------------------------------
# Basic classification metrics
# ---------------------------------------------------------------------------

def precision_recall_f1(y_true: np.ndarray,
                         y_pred: np.ndarray) -> dict[str, float]:
    """
    Compute precision, recall, and F1-score for binary labels.

    Args:
        y_true: Ground-truth binary labels (1 = duplicate).
        y_pred: Predicted binary labels.

    Returns:
        Dict with keys 'precision', 'recall', 'f1'.
    """
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {"precision": precision, "recall": recall, "f1": f1}


def roc_metrics(y_true: np.ndarray,
                scores: np.ndarray) -> dict[str, np.ndarray | float]:
    """
    Compute ROC curve and AUC.

    Args:
        y_true:  Ground-truth binary labels.
        scores:  Continuous similarity scores (higher = more similar).

    Returns:
        Dict with 'fpr', 'tpr', 'thresholds', 'auc'.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "auc": roc_auc}


def pr_curve(y_true: np.ndarray,
             scores: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute Precision–Recall curve.

    Returns:
        Dict with 'precision', 'recall', 'thresholds'.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return {"precision": precision, "recall": recall,
            "thresholds": thresholds}


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def average_precision(relevant: list[int], ranked_list: list[int]) -> float:
    """
    Compute Average Precision (AP) for a single query.

        AP(q) = (1 / R_q) Σ_i  P(i) · rel(i)

    Args:
        relevant:    List of relevant (ground-truth duplicate) item IDs.
        ranked_list: Items ranked by decreasing similarity score.

    Returns:
        Average precision (float).
    """
    relevant_set = set(relevant)
    n_relevant   = len(relevant_set)
    if n_relevant == 0:
        return 0.0

    hits = 0
    sum_precision = 0.0
    for rank, item in enumerate(ranked_list, start=1):
        if item in relevant_set:
            hits += 1
            sum_precision += hits / rank

    return sum_precision / n_relevant


def mean_average_precision(relevant_lists: list[list[int]],
                            ranked_lists: list[list[int]]) -> float:
    """
    MAP = (1/Q) Σ_q AP(q)

    Args:
        relevant_lists: List of relevant item sets, one per query.
        ranked_lists:   List of ranked retrieval results, one per query.

    Returns:
        MAP score (float).
    """
    if len(relevant_lists) != len(ranked_lists):
        raise ValueError("relevant_lists and ranked_lists must have equal length.")
    aps = [average_precision(rel, ranked)
           for rel, ranked in zip(relevant_lists, ranked_lists)]
    return float(np.mean(aps))


def dcg_at_k(ranked_relevances: list[int], k: int) -> float:
    """
    Discounted Cumulative Gain at rank k.

        DCG@k = Σ_{i=1}^{k}  (2^rel_i − 1) / log2(i + 1)

    Args:
        ranked_relevances: Relevance scores in ranked order (1 = relevant).
        k:                 Cutoff rank.

    Returns:
        DCG@k (float).
    """
    dcg = 0.0
    for i, rel in enumerate(ranked_relevances[:k], start=1):
        dcg += (2 ** rel - 1) / np.log2(i + 1)
    return dcg


def ndcg_at_k(ranked_relevances: list[int], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at rank k.

        NDCG@k = DCG@k / IDCG@k

    Args:
        ranked_relevances: Relevance scores in ranked order.
        k:                 Cutoff rank.

    Returns:
        NDCG@k in [0, 1].
    """
    ideal = sorted(ranked_relevances, reverse=True)
    idcg  = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_relevances, k) / idcg


def mean_ndcg(ranked_relevances_list: list[list[int]], k: int) -> float:
    """Mean NDCG@k over a set of queries."""
    return float(np.mean([ndcg_at_k(rels, k)
                          for rels in ranked_relevances_list]))


# ---------------------------------------------------------------------------
# Set overlap metric
# ---------------------------------------------------------------------------

def jaccard_similarity(predicted: set, ground_truth: set) -> float:
    """
    Jaccard similarity index.

        J(P, Q) = |P ∩ Q| / |P ∪ Q|

    Args:
        predicted:    Set of predicted duplicate item IDs.
        ground_truth: Set of true duplicate item IDs.

    Returns:
        Jaccard score in [0, 1].
    """
    if not predicted and not ground_truth:
        return 1.0
    intersection = len(predicted & ground_truth)
    union        = len(predicted | ground_truth)
    return intersection / union if union > 0 else 0.0


def mean_jaccard(predicted_sets: list[set],
                 ground_truth_sets: list[set]) -> float:
    """Mean Jaccard similarity over a collection of queries."""
    return float(np.mean([jaccard_similarity(p, g)
                          for p, g in zip(predicted_sets, ground_truth_sets)]))


# ---------------------------------------------------------------------------
# Runtime utilities
# ---------------------------------------------------------------------------

class Timer:
    """Context manager and callable timer (wall-clock seconds)."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float | None = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed = time.perf_counter() - self._start  # type: ignore[operator]


def measure_runtime(fn, *args, **kwargs):
    """
    Run *fn* with the given arguments and return (result, elapsed_seconds).
    """
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    return result, elapsed
