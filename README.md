# Student Performance Prediction Using Machine Learning

A complete Streamlit application for analyzing UCI Student Performance datasets, comparing machine learning regressors, predicting final grades, identifying academically at-risk students, and generating reports.

## Features

- CSV upload and UCI Mathematics/Portuguese dataset support
- Data validation, preprocessing, duplicates, missing values, and outliers
- Interactive Plotly and Seaborn-style analytics
- Correlation and feature-importance analysis
- Linear Regression, Decision Tree, Random Forest, and Gradient Boosting comparison
- G1/G2 and early-prediction scenarios
- Individual and bulk prediction
- What-if analysis, risk levels, recommendations, and student comparison
- SQLite prediction history
- CSV export and PDF reports

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

## Datasets

The project includes the official UCI Mathematics and Portuguese datasets in `data/`. They contain 395 and 649 records respectively. The target is `G3`.

## Prediction Scenarios

**Scenario 1:** Uses G1 and G2 for later-stage prediction. G1 and G2 are strong predictors but are not available for true early prediction.

**Scenario 2:** Uses demographics and academic context without G1/G2 for earlier estimates.

## Evaluation

Models are evaluated on unseen test data using MAE, MSE, RMSE, and R2. RMSE is used to select the best model. R2 is a regression fit measure, not classification accuracy.
