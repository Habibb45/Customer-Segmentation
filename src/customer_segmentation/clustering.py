from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def determine_optimal_k(features: pd.DataFrame, k_values: range = range(2, 11), random_state: int = 42) -> pd.DataFrame:
    records: list[dict[str, float]] = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(features)
        records.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(features, labels)) if len(set(labels)) > 1 else np.nan,
            }
        )
    return pd.DataFrame(records)


def fit_kmeans_clustering(features: pd.DataFrame, n_clusters: int, random_state: int = 42) -> tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(features)
    return model, labels


def fit_hierarchical_clustering(features: pd.DataFrame, n_clusters: int) -> tuple[AgglomerativeClustering, np.ndarray]:
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(features)
    return model, labels


def project_clusters(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    projection = PCA(n_components=2, random_state=42).fit_transform(features)
    return pd.DataFrame(
        {
            "PC1": projection[:, 0],
            "PC2": projection[:, 1],
            "Cluster": labels.astype(int),
        }
    )
