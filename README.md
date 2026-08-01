# Advertising Sales Prediction — Random Forest + Model Deployment

A machine learning regression project that predicts **product sales** based on
TV, Radio, and Newspaper advertising budgets, with a full train/validation/holdout
evaluation strategy and model saving for deployment.

---

## Dataset

- **File:** `Advertising.csv`
- **Size:** 200 samples
- **Features:**

| Column | Description |
|--------|-------------|
| `TV` | TV advertising budget ($thousands) |
| `Radio` | Radio advertising budget ($thousands) |
| `Newspaper` | Newspaper advertising budget ($thousands) |

- **Target:** `Sales` (units sold in thousands)

### Key Stats

Mean Sales: 14.02
Std Sales: 5.22
Min Sales: 1.60
Max Sales: 27.00


---

## Data Splitting Strategy

A **3-way split** was used to properly evaluate the model:

```python
# Step 1: Train/Test split (70/30)
X_train, X_test = train_test_split(X, test_size=0.3, random_state=101)

# Step 2: Validation/Holdout split (50/50 of full data)
X_validation, X_holdout_test = train_test_split(X, test_size=0.5, random_state=101)
```

| Split | Size | Purpose |
|-------|------|---------|
| `X_train` | 140 | Train the model |
| `X_validation` | 100 | Tune and evaluate during development |
| `X_holdout_test` | 100 | Final unbiased evaluation |

---

## Model — Random Forest Regressor

```python
RandomForestRegressor(n_estimators=30, random_state=101)
```

---

## Results

### Validation Set Performance

| Metric | Value |
|--------|-------|
| MAE | **0.297** |
| RMSE | **0.408** |

> MAE of 0.297 on a target with mean 14.02 — error is only ~2% of mean sales.

### Holdout Test Performance (Final)

| Metric | Value |
|--------|-------|
| MAE | **0.501** |
| RMSE | **0.694** |

> Slightly higher error on holdout — expected and acceptable.
> Still less than 5% of mean sales value.

---

## Model Saving & Loading

### Save

```python
import joblib

# Save trained model (fit on full dataset)
final_model = RandomForestRegressor(n_estimators=30, random_state=101)
final_model.fit(X, y)
joblib.dump(final_model, 'final_model.pk1')

# Save column names for validation at inference time
joblib.dump(list(X.columns), 'col_names.pk1')
```

> The final model is retrained on the **full dataset** before saving —
> more data = better generalization in production.

### Load & Predict

```python
loaded_model = joblib.load('final_model.pk1')
new_columns  = joblib.load('col_names.pk1')

loaded_model.predict([[1, 200.1, 47.8, 69.2]])
# Output: array([22.72333333])
```

> Predicted sales ≈ **22.72 thousand units** for the given ad budget.

---

## Libraries Used

- `pandas` — data loading and exploration
- `scikit-learn`:
  - `RandomForestRegressor`
  - `train_test_split`
  - `mean_absolute_error`, `mean_squared_error`
- `joblib` — model serialization and loading

---


## Key Takeaways

| Metric | Value |
|--------|-------|
| Training samples | 140 |
| Validation MAE | 0.297 |
| Holdout MAE | 0.501 |
| Predicted sales (example) | **22.72k units** |

> **Lesson 1:** Always keep a **holdout test set** completely untouched
> during development — it gives an honest estimate of real-world performance.

> **Lesson 2:** Refit the final model on the **entire dataset** before
> saving — you want to use all available data in production.

> **Lesson 3:** `joblib` is the standard way to persist sklearn models —
> always save column names alongside the model to catch feature mismatch
> errors at inference time.
