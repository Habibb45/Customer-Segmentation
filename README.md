# Machine Learning Customer Segmentation

A complete customer segmentation project that uses synthetic customer data, exploratory analysis, feature engineering, clustering, and a Streamlit dashboard to turn behavioral signals into actionable customer personas.

## Project Goals

- Analyze customer behavior with data cleaning and exploration.
- Build clustering models with K-Means and hierarchical clustering.
- Compare cluster quality using silhouette score and visual inspection.
- Translate clusters into business-friendly customer personas.
- Present the results in a Streamlit dashboard.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Streamlit

## Project Structure

- `notebooks/` - exploratory notebook and analysis workflow
- `src/customer_segmentation/` - reusable project code
- `app/` - Streamlit dashboard
- `data/` - raw and processed data
- `reports/` - project documentation and findings

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run the dashboard with `streamlit run app/streamlit_app.py`.
4. Open the notebook in `notebooks/` for the full workflow.

## What the Project Includes

- Synthetic customer dataset generation
- Data loading and quality checks
- Cleaning, duplicate removal, outlier handling, and type correction
- EDA visualizations
- Feature engineering and scaling
- K-Means and hierarchical clustering
- Silhouette evaluation and cluster visualization
- Business persona generation and recommendations
- A Streamlit dashboard for interactive review
