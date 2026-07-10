from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_segmentation.pipeline import build_segmentation_artifacts, save_demo_dataset

sns.set_theme(style="whitegrid")


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "raw" / "customer_data.csv"
    save_demo_dataset(data_path, num_customers=500, random_state=42)

    artifacts = build_segmentation_artifacts(num_customers=500, random_state=42)

    print("Dataset shape:", artifacts.raw_data.shape)
    print("K-Means metrics:", artifacts.kmeans_metrics)
    print("Hierarchical metrics:", artifacts.hierarchical_metrics)
    print("Cluster insights:\n", artifacts.cluster_insights)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(artifacts.raw_data["Age"], kde=True, ax=axes[0, 0], color="#3B82F6")
    axes[0, 0].set_title("Age Distribution")
    sns.histplot(artifacts.raw_data["Annual_Income"], kde=True, ax=axes[0, 1], color="#10B981")
    axes[0, 1].set_title("Income Distribution")
    sns.histplot(artifacts.raw_data["Spending_Score"], kde=True, ax=axes[1, 0], color="#F59E0B")
    axes[1, 0].set_title("Spending Score Distribution")
    sns.heatmap(artifacts.raw_data.select_dtypes(include="number").corr(), annot=True, cmap="Blues", ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    kmeans_plot = artifacts.kmeans_projection.copy()
    kmeans_plot["Cluster"] = kmeans_plot["Cluster"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=kmeans_plot, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=ax)
    ax.set_title("K-Means Segments")
    plt.show()


if __name__ == "__main__":
    main()
