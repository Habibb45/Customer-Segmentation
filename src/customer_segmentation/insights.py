from __future__ import annotations

import pandas as pd


def generate_cluster_insights(data: pd.DataFrame, cluster_column: str = "KMeans_Cluster") -> pd.DataFrame:
    grouped = data.groupby(cluster_column).agg(
        Age_mean=("Age", "mean"),
        Annual_Income_mean=("Annual_Income", "mean"),
        Spending_Score_mean=("Spending_Score", "mean"),
        Purchase_Frequency_mean=("Purchase_Frequency", "mean"),
        Average_Order_Value_mean=("Average_Order_Value", "mean"),
        Website_Visits_mean=("Website_Visits", "mean"),
        Customer_Value_Score_mean=("Customer_Value_Score", "mean"),
        customers=("Customer_ID", "count"),
    ).reset_index()

    grouped["Persona"] = grouped.apply(_persona_label, axis=1)
    grouped["Business_Recommendation"] = grouped["Persona"].map(_recommendation_for_persona)
    return grouped.sort_values(cluster_column).reset_index(drop=True)


def _persona_label(row: pd.Series) -> str:
    if row["Annual_Income_mean"] >= 70000 and row["Spending_Score_mean"] >= 65:
        return "Premium Customers"
    if row["Purchase_Frequency_mean"] >= 10 and row["Customer_Value_Score_mean"] >= 60:
        return "Loyal Customers"
    if row["Spending_Score_mean"] <= 40:
        return "Budget Customers"
    return "Growth Potential Customers"


def _recommendation_for_persona(persona: str) -> str:
    recommendations = {
        "Premium Customers": "Offer premium perks, early access, and exclusive bundles.",
        "Loyal Customers": "Reward repeat buying with loyalty points and retention offers.",
        "Budget Customers": "Focus on discounts, value packs, and price-led messaging.",
        "Growth Potential Customers": "Use nurture campaigns and personalized recommendations to raise order value.",
    }
    return recommendations[persona]
