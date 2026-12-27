# California Housing Price Prediction (Regression)

This project predicts the median house value of California districts from census features, and compares a linear model with a decision tree.

## Dataset
- California Housing dataset, loaded with `fetch_california_housing` from scikit-learn
- 20,640 samples and 8 features: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- Target: `MedHouseVal` (median house value, in units of $100,000), a continuous number, so this is a regression problem
- No missing values; some features have outliers (for example `AveRooms` up to about 142 while the mean is about 5.4)

## Method
1. Exploratory data analysis (`head`, `describe`, `isnull`)
2. Train/test split (80/20, `random_state=42`)
3. Models: `LinearRegression` and `DecisionTreeRegressor`
4. `max_depth` of the tree chosen with 5-fold Cross-Validation on the training set only (depth 1 to 10)
5. Final models trained on the whole training set and evaluated once on the test set
6. Metrics: R² and RMSE

## Results

| Model | R² (test) | RMSE (test) |
|---|---|---|
| Linear Regression | 0.576 | 0.746 |
| Decision Tree (max_depth=8) | 0.678 | 0.650 |

- CV score of the linear model: about 0.61; CV score of the tree at depth 8: about 0.70
- The tree's average error is about $65K, compared with about $75K for the linear model
- The linear model underfits (low R² on both train and test). The tree does better, likely because the relation between price and features such as location (`Latitude`, `Longitude`) is not linear.

## What I learned
- In regression, accuracy is meaningless; R² and RMSE are used instead
- Compare train and test scores to detect underfitting and overfitting
- Choose hyperparameters with cross-validation, not with the test set (avoids data leakage)
- Compare models fairly: same data and same evaluation method
- Sanity-check metrics: a higher R² should come with a lower RMSE

## Requirements
```
pip install -r requirements.txt
```
Then open `housing_regression.ipynb` in Jupyter and run all cells.