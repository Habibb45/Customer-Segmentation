# Customer Segmentation Report

## Problem

The business goal is to group customers into meaningful segments based on behavior, value, and purchasing patterns. A good segmentation strategy helps marketing, product, and retention teams target the right customers with the right offers.

## Dataset

The project uses a customer dataset with the following fields:

- Customer_ID
- Age
- Gender
- Annual_Income
- Spending_Score
- Purchase_Frequency
- Average_Order_Value
- Website_Visits
- Product_Category

The project can work with a generated dataset that mimics realistic customer behavior for demonstration and experimentation.

## Methodology

1. Load and inspect the dataset with Pandas.
2. Clean the data by handling missing values, removing duplicates, correcting types, and limiting outliers.
3. Explore the data with summary statistics and visualizations.
4. Engineer business-relevant features such as average spending, purchase frequency score, and customer value score.
5. Normalize the feature matrix with StandardScaler.
6. Train K-Means clustering and use the elbow method to select a suitable number of clusters.
7. Train hierarchical clustering and compare the segment structure.
8. Evaluate the models with silhouette score and cluster visualizations.
9. Convert clusters into customer personas and business recommendations.

## Results

The project is designed to expose groups such as premium customers, loyal customers, budget-sensitive customers, and high-value frequent buyers. The final segment labels depend on the generated data and model settings, but the workflow is built to surface stable, explainable customer groups.

## Business Impact

- Improve campaign targeting by tailoring offers to each segment.
- Increase retention by identifying loyal and high-value customers.
- Reduce wasted spend by avoiding one-size-fits-all messaging.
- Support merchandising and pricing decisions with behavioral evidence.
- Give stakeholders an interactive dashboard for fast exploration of the segments.
