# Rainfall Prediction Model

This project trains a dependency-free machine learning pipeline for the dataset in [`archive/synthetic_rainfall_data.csv`](/home/pradeep/AIML/archive/synthetic_rainfall_data.csv).

## Modeling approach

The target column is `rainfall_mm`, which is continuous but highly zero-inflated. About `69.08%` of rows have zero rainfall, so the model uses a two-stage approach:

1. Logistic regression predicts whether a row is a rain day (`rainfall_mm > 0`).
2. Ridge linear regression predicts rainfall amount on a `log1p` scale.

This gives both:

- Classification outputs: `F2`, accuracy, precision, recall
- Regression outputs: `MAE`, `RMSE`, `R2`

Hyperparameter tuning is included:

- Logistic regression: learning rate, epochs, L2 regularization, decision threshold
- Ridge regression: L2 regularization strength

## Files

- [`rainfall_model.py`](/home/pradeep/AIML/rainfall_model.py): training and prediction script
- [`artifacts/rainfall_model.json`](/home/pradeep/AIML/artifacts/rainfall_model.json): saved trained model
- [`artifacts/metrics.json`](/home/pradeep/AIML/artifacts/metrics.json): validation and test metrics
- [`artifacts/predictions.csv`](/home/pradeep/AIML/artifacts/predictions.csv): example prediction output

## Train

```bash
python3 rainfall_model.py train \
  --data archive/synthetic_rainfall_data.csv \
  --model-out artifacts/rainfall_model.json \
  --metrics-out artifacts/metrics.json
```

Training now also produces:

- `artifacts/visualizations/` — plots comparing actual vs predicted rainfall and classification performance
- `artifacts/csv_exports/` — prediction CSVs for each category, rain/no-rain splits, and actual vs predicted records
- `artifacts/reports/methods_and_algorithms.md` — description of preprocessing, models, and tuning

## Predict on future data

Your future CSV must contain the same feature columns as the training data, except `rainfall_mm` is not required.

```bash
python3 rainfall_model.py predict \
  --model artifacts/rainfall_model.json \
  --input archive/future_sample.csv \
  --output artifacts/predictions.csv
```

The prediction file includes:

- `rain_probability`
- `predicted_rainfall_mm`
- `predicted_rain_day`

## Latest metrics

Test-set results from the current training run:

- Accuracy: `0.9000`
- F2 score: `0.8854`
- Precision: `0.7947`
- Recall: `0.9114`
- MAE: `9.1958`
- RMSE: `20.2524`
- R2: `0.3111`
# AIML

cd ~/AIML

# Step 1: Train the model (first time)
python3 rainfall_date_predictor.py --train-only

# Step 2: Predict a specific date
.venv/bin/python rainfall_date_predictor.py --date 2026-07-15

# Step 3: 7-day forecast
python3 rainfall_date_predictor.py --week 2026-06-01

# Step 4: Interactive mode (type dates continuously)
python3 rainfall_date_predictor.py
