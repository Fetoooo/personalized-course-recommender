# Personalized Course Recommendation Application (Data Mining Final Project)

An end-to-end Data Mining & Recommender System that suggests personalized courses and prerequisite-valid multi-semester learning paths based on students' **previous grades**, **interests**, **completed courses**, and **learning behavior**.

## Key Features
1. **Authentic Dirty Raw Data & Full Cleaning Pipeline (`src/data_generator.py`, `src/preprocessing.py`)**
   - Generates uncleaned raw CSVs (`data/raw/`) containing missing values, exact & near-duplicate records, invalid domain outliers (e.g., negative study hours, GPA > 4.0, scores > 100), and inconsistent casing/typos.
   - Audits raw defects, deduplicates, normalizes categories, recovers missing grades from letter grades, clips/imputes outliers, engineers composite behavioral features (`engagement_index`, `learning_efficiency`), applies One-Hot / Multi-Hot / Ordinal encoding, and scales features with `StandardScaler` & `MinMaxScaler`.
2. **Exploration (Before Cleaning) & Post-Preparation (After Cleaning) Visuals (`src/visualizations.py`)**
   - Missing value diagnostics, raw vs. cleaned outlier boxplots, typo consolidation charts, scaling distribution comparisons, correlation heatmaps, and track analytics.
3. **Association Rule Mining (`src/association_mining.py`)**
   - Runs both **Apriori** and **FP-Growth** (`mlxtend`) on completed-course baskets, benchmarks runtime & rule metrics, visualizes Support/Confidence/Lift, and builds a co-completion network graph.
4. **Collaborative Filtering & Evaluation (`src/collaborative_filtering.py`)**
   - Implements **User-Based CF** (rating + behavioral profile similarity), **Item-Based CF**, **SVD Matrix Factorization**, and a **Hybrid CF Ensemble**, evaluated offline using **RMSE**, **MAE**, **Precision@5**, and **Recall@5**.
5. **Hybrid Recommender & Learning Path Generator (`src/recommender.py`)**
   - Combines Association Rules + Collaborative Filtering + Profile/Behavior Fit, enforces course prerequisites, explains *why* each course was recommended, and constructs multi-semester roadmaps.
6. **Interactive Streamlit Web App (`app.py`) & Executed Jupyter Notebook (`notebooks/Course_Recommendation_Data_Mining.ipynb`)**

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v
```
