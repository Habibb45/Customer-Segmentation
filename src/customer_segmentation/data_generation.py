from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PRODUCT_CATEGORIES = ["Electronics", "Fashion", "Home", "Beauty", "Sports"]
GENDERS = ["Male", "Female", "Other"]


def generate_customer_dataset(num_customers: int = 500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    customer_ids = [f"CUST-{index + 1:04d}" for index in range(num_customers)]
    age = np.clip(rng.normal(39, 12, num_customers), 18, 70).round().astype(int)
    gender = rng.choice(GENDERS, size=num_customers, p=[0.48, 0.48, 0.04])
    annual_income = np.clip(rng.normal(65000, 25000, num_customers), 15000, 180000).round(2)

    income_scaled = (annual_income - annual_income.min()) / (annual_income.max() - annual_income.min() + 1e-9)
    age_balance = 1 - np.minimum(np.abs(age - 35) / 35, 1)
    spending_score = np.clip(30 + 45 * income_scaled + 20 * age_balance + rng.normal(0, 8, num_customers), 1, 100).round(2)
    purchase_frequency = np.clip(np.round(1 + 12 * income_scaled + 0.06 * spending_score + rng.normal(0, 2, num_customers)), 1, 30).astype(int)
    average_order_value = np.clip(15 + annual_income / 5000 + spending_score * 3.8 + rng.normal(0, 12, num_customers), 10, 600).round(2)
    website_visits = np.clip(np.round(5 + 18 * (100 - spending_score) / 100 + rng.normal(0, 3, num_customers)), 1, 60).astype(int)
    product_category = rng.choice(PRODUCT_CATEGORIES, size=num_customers, p=[0.24, 0.24, 0.18, 0.18, 0.16])

    data = pd.DataFrame(
        {
            "Customer_ID": customer_ids,
            "Age": age,
            "Gender": gender,
            "Annual_Income": annual_income,
            "Spending_Score": spending_score,
            "Purchase_Frequency": purchase_frequency,
            "Average_Order_Value": average_order_value,
            "Website_Visits": website_visits,
            "Product_Category": product_category,
        }
    )

    return data


def save_customer_dataset(path: str | Path, num_customers: int = 500, random_state: int = 42) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    generate_customer_dataset(num_customers=num_customers, random_state=random_state).to_csv(output_path, index=False)
    return output_path
