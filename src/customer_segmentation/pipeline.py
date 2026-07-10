from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .clustering import determine_optimal_k, fit_hierarchical_clustering, fit_kmeans_clustering, project_clusters
from .data_generation import generate_customer_dataset, save_customer_dataset
from .evaluation import evaluate_cluster_labels
from .insights import generate_cluster_insights
from .preprocessing import clean_customer_data, engineer_features, scale_features, select_clustering_features


@dataclass
class SegmentationArtifacts:
    raw_data: pd.DataFrame
    cleaned_data: pd.DataFrame
    feature_data: pd.DataFrame
    scaled_features: pd.DataFrame
    elbow_data: pd.DataFrame
    kmeans_labels: pd.Series
    hierarchical_labels: pd.Series
    kmeans_projection: pd.DataFrame
    hierarchical_projection: pd.DataFrame
    cluster_insights: pd.DataFrame
    kmeans_metrics: dict[str, float | int]
    hierarchical_metrics: dict[str, float | int]


def build_segmentation_artifacts(num_customers: int = 500, random_state: int = 42) -> SegmentationArtifacts:
    raw_data = generate_customer_dataset(num_customers=num_customers, random_state=random_state)
    cleaned_data, _ = clean_customer_data(raw_data)
    feature_data = engineer_features(cleaned_data)
    clustering_features = select_clustering_features(feature_data)
    scaled_features, _ = scale_features(clustering_features)
    elbow_data = determine_optimal_k(scaled_features)
    selected_k = _choose_cluster_count(elbow_data)

    _, kmeans_labels_array = fit_kmeans_clustering(scaled_features, selected_k, random_state=random_state)
    _, hierarchical_labels_array = fit_hierarchical_clustering(scaled_features, selected_k)

    feature_data = feature_data.copy()
    feature_data["KMeans_Cluster"] = kmeans_labels_array
    feature_data["Hierarchical_Cluster"] = hierarchical_labels_array

    kmeans_projection = project_clusters(scaled_features, kmeans_labels_array)
    hierarchical_projection = project_clusters(scaled_features, hierarchical_labels_array)
    cluster_insights = generate_cluster_insights(feature_data, cluster_column="KMeans_Cluster")
    kmeans_metrics = evaluate_cluster_labels(scaled_features, kmeans_labels_array)
    hierarchical_metrics = evaluate_cluster_labels(scaled_features, hierarchical_labels_array)

    return SegmentationArtifacts(
        raw_data=raw_data,
        cleaned_data=cleaned_data,
        feature_data=feature_data,
        scaled_features=scaled_features,
        elbow_data=elbow_data,
        kmeans_labels=pd.Series(kmeans_labels_array, index=feature_data.index, name="KMeans_Cluster"),
        hierarchical_labels=pd.Series(hierarchical_labels_array, index=feature_data.index, name="Hierarchical_Cluster"),
        kmeans_projection=kmeans_projection,
        hierarchical_projection=hierarchical_projection,
        cluster_insights=cluster_insights,
        kmeans_metrics=kmeans_metrics,
        hierarchical_metrics=hierarchical_metrics,
    )


def save_demo_dataset(output_path: str | Path, num_customers: int = 500, random_state: int = 42) -> Path:
    return save_customer_dataset(output_path, num_customers=num_customers, random_state=random_state)


def _choose_cluster_count(elbow_data: pd.DataFrame) -> int:
    valid_rows = elbow_data.dropna(subset=["silhouette"])
    if valid_rows.empty:
        return 4
    return int(valid_rows.loc[valid_rows["silhouette"].idxmax(), "k"])
