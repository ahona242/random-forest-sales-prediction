# Random Forest Sales Prediction

A Random Forest Regression model that predicts `Sales` from marketing and market-condition features, built with scikit-learn.

## Dataset

`random_forest_regression_dataset.csv` — 120,000 rows with the following columns:

| Column | Description |
|---|---|
| `Marketing_Spend` | Amount spent on marketing |
| `Customer_Visits` | Number of customer visits |
| `Discount_Offered` | Discount percentage offered |
| `Seasonality_Index` | Index representing seasonal demand effects |
| `Economic_Indicator` | General economic condition indicator |
| `Competition_Spend` | Estimated competitor marketing spend |
| `Sales` | Target variable — actual sales figure |

## Approach

1. Load and inspect the dataset with pandas.
2. Split into train (70%) and test (30%) sets.
3. Train a `RandomForestRegressor` (`n_estimators=100`, `max_depth=10`, `random_state=42`).
4. Evaluate with R², MAE, MSE, and RMSE on both train and test sets.
5. Check for overfitting/underfitting based on the train/test R² gap.
6. Rank features by importance.
7. Visualize a few individual trees from the forest.

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
```

Install with:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Usage

Open `Random_forest_full_code.ipynb` in Jupyter and run all cells in order. Make sure `random_forest_regression_dataset.csv` is in the same folder as the notebook.

## Results

The model's train/test R² are printed at the end of the notebook, along with a feature importance ranking — `Marketing_Spend` is the strongest predictor of `Sales` in this dataset.
