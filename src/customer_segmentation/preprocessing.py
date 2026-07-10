from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_COLUMNS = [
    "Age",
    "Annual_Income",
    "Spending_Score",
    "Purchase_Frequency",
    "Average_Order_Value",
    "Website_Visits",
]


def clean_customer_data(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    cleaned = data.copy()
    report = {
        "missing_values_filled": 0,
        "duplicates_removed": 0,
        "outliers_capped": 0,
    }

    report["duplicates_removed"] = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for column in cleaned.columns:
        if cleaned[column].isna().any():
            missing_count = int(cleaned[column].isna().sum())
            report["missing_values_filled"] += missing_count
            if cleaned[column].dtype.kind in "biufc":
                cleaned[column] = cleaned[column].fillna(cleaned[column].median())
            else:
                cleaned[column] = cleaned[column].fillna(cleaned[column].mode(dropna=True).iloc[0] if not cleaned[column].mode(dropna=True).empty else "Unknown")

    for column in NUMERIC_COLUMNS:
        lower_bound, upper_bound = _outlier_bounds(cleaned[column])
        capped_values = cleaned[column].where(cleaned[column].between(lower_bound, upper_bound), cleaned[column].clip(lower_bound, upper_bound))
        report["outliers_capped"] += int((cleaned[column] != capped_values).sum())
        cleaned[column] = capped_values

    cleaned["Customer_ID"] = cleaned["Customer_ID"].astype(str)
    cleaned["Gender"] = cleaned["Gender"].astype(str).str.title()
    cleaned["Product_Category"] = cleaned["Product_Category"].astype(str).str.title()
    cleaned["Age"] = cleaned["Age"].round().astype(int)
    cleaned["Purchase_Frequency"] = cleaned["Purchase_Frequency"].round().astype(int)
    cleaned["Website_Visits"] = cleaned["Website_Visits"].round().astype(int)

    return cleaned, report


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    engineered = data.copy()
    engineered["Average_Spending"] = engineered["Average_Order_Value"] * engineered["Purchase_Frequency"]
    engineered["Purchase_Frequency_Score"] = (engineered["Purchase_Frequency"] / engineered["Purchase_Frequency"].max()) * 100
    income_score = (engineered["Annual_Income"] / engineered["Annual_Income"].max()) * 100
    engineered["Customer_Value_Score"] = (
        0.45 * engineered["Spending_Score"]
        + 0.35 * engineered["Purchase_Frequency_Score"]
        + 0.20 * income_score
    ).round(2)
    return engineered


def select_clustering_features(data: pd.DataFrame) -> pd.DataFrame:
    feature_columns = [
        "Age",
        "Annual_Income",
        "Spending_Score",
        "Purchase_Frequency",
        "Average_Order_Value",
        "Website_Visits",
        "Average_Spending",
        "Purchase_Frequency_Score",
        "Customer_Value_Score",
    ]
    return data[feature_columns].copy()


def scale_features(features: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(features)
    scaled = pd.DataFrame(scaled_array, columns=features.columns, index=features.index)
    return scaled, scaler


def _outlier_bounds(series: pd.Series) -> tuple[float, float]:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return lower_bound, upper_bound
