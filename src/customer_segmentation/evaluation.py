from __future__ import annotations

import pandas as pd
from sklearn.metrics import silhouette_score


def silhouette_from_labels(features: pd.DataFrame, labels) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(features, labels))


def evaluate_cluster_labels(features: pd.DataFrame, labels) -> dict[str, float | int]:
    unique_clusters = len(set(labels))
    score = silhouette_from_labels(features, labels)
    return {
        "cluster_count": unique_clusters,
        "silhouette_score": score,
    }
