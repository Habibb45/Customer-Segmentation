from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_segmentation.pipeline import build_segmentation_artifacts, save_demo_dataset

st.set_page_config(page_title="Customer Segmentation Dashboard", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data(show_spinner=False)
def load_artifacts(num_customers: int, random_state: int):
    return build_segmentation_artifacts(num_customers=num_customers, random_state=random_state)


@st.cache_data(show_spinner=False)
def ensure_dataset_path() -> Path:
    data_path = PROJECT_ROOT / "data" / "raw" / "customer_data.csv"
    if not data_path.exists():
        save_demo_dataset(data_path)
    return data_path


def main() -> None:
    st.title("Customer Segmentation Dashboard")
    st.caption("Explore customer behavior, model clusters, and recommended business actions.")

    with st.sidebar:
        st.header("Controls")
        num_customers = st.slider("Synthetic customer count", min_value=200, max_value=2000, value=500, step=50)
        random_state = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)
        ensure_dataset_path()

    artifacts = load_artifacts(int(num_customers), int(random_state))

    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Customers", f"{len(artifacts.raw_data):,}")
    metric_b.metric("K-Means Silhouette", f"{artifacts.kmeans_metrics['silhouette_score']:.3f}")
    metric_c.metric("Hierarchical Silhouette", f"{artifacts.hierarchical_metrics['silhouette_score']:.3f}")
    metric_d.metric("Clusters", f"{artifacts.kmeans_metrics['cluster_count']}")

    tab_overview, tab_clusters, tab_insights = st.tabs(["Dataset Overview", "Cluster Visualization", "Customer Segment Analysis"])

    with tab_overview:
        overview_left, overview_right = st.columns(2)
        with overview_left:
            st.subheader("Dataset Preview")
            st.dataframe(artifacts.raw_data.head(10), use_container_width=True)
        with overview_right:
            st.subheader("Customer Statistics")
            summary = artifacts.raw_data.describe(include="all").transpose().reset_index()
            st.dataframe(summary, use_container_width=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        sns.histplot(artifacts.raw_data["Age"], kde=True, ax=axes[0, 0], color="#3B82F6")
        axes[0, 0].set_title("Age Distribution")
        sns.histplot(artifacts.raw_data["Annual_Income"], kde=True, ax=axes[0, 1], color="#10B981")
        axes[0, 1].set_title("Income Distribution")
        sns.histplot(artifacts.raw_data["Spending_Score"], kde=True, ax=axes[1, 0], color="#F59E0B")
        axes[1, 0].set_title("Spending Score Distribution")
        sns.heatmap(artifacts.raw_data.select_dtypes(include="number").corr(), annot=True, cmap="Blues", ax=axes[1, 1])
        axes[1, 1].set_title("Correlation Heatmap")
        st.pyplot(fig)

    with tab_clusters:
        st.subheader("K-Means Cluster View")
        kmeans_plot = artifacts.kmeans_projection.copy()
        kmeans_plot["Cluster"] = kmeans_plot["Cluster"].astype(str)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=kmeans_plot, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=ax)
        ax.set_title("K-Means Customer Segments")
        st.pyplot(fig)

        st.subheader("Hierarchical Cluster View")
        hierarchical_plot = artifacts.hierarchical_projection.copy()
        hierarchical_plot["Cluster"] = hierarchical_plot["Cluster"].astype(str)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=hierarchical_plot, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=ax)
        ax.set_title("Hierarchical Customer Segments")
        st.pyplot(fig)

        st.subheader("Elbow Method")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(data=artifacts.elbow_data, x="k", y="inertia", marker="o", ax=ax)
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Inertia")
        ax.set_title("K-Means Elbow Curve")
        st.pyplot(fig)

    with tab_insights:
        st.subheader("Cluster Personas")
        st.dataframe(artifacts.cluster_insights, use_container_width=True)
        st.subheader("Business Recommendations")
        for _, row in artifacts.cluster_insights.iterrows():
            with st.expander(f"Cluster {int(row['KMeans_Cluster'])}: {row['Persona']}"):
                st.write(f"**Customers:** {int(row['customers'])}")
                st.write(f"**Average income:** {row['Annual_Income_mean']:.2f}")
                st.write(f"**Average spending score:** {row['Spending_Score_mean']:.2f}")
                st.write(f"**Recommendation:** {row['Business_Recommendation']}")

        st.subheader("Customer Behavior Analysis")
        behavior = artifacts.feature_data.groupby("KMeans_Cluster")[
            ["Annual_Income", "Spending_Score", "Purchase_Frequency", "Average_Order_Value", "Website_Visits", "Customer_Value_Score"]
        ].mean()
        st.dataframe(behavior, use_container_width=True)


if __name__ == "__main__":
    main()
