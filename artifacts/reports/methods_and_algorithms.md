# Rainfall Model Methods & Algorithms

Generated: 2026-04-11 10:46:33.776408

## Model Structure

- **Classification stage**: Logistic Regression predicts `rainfall_mm > 0`.
- **Regression stage**: Ridge Regression predicts rain amount on `log1p(rainfall_mm)`.
- **Standardization**: z-score scaling with training set mean and std.
- **Target transform**: `log1p` is used to reduce skew and improve regression fit.

## Algorithms Used

- `Logistic Regression` — linear classification with L2 regularization.
- `Ridge Regression` — linear regression with L2 penalty for regularisation.
- `train_test_split` — data splitting for validation and test evaluation.

## Hyperparameters

- Logistic learning rate: `0.03`
- Logistic epochs: `25.0`
- Logistic L2 penalty: `0.0`
- Ridge penalty: `0.0`

## Exported Outputs

- Visualizations: `artifacts/visualizations`
- CSV exports: `artifacts/csv_exports`
- Reports: `artifacts/reports`

## Evaluation Metrics

- Test classification F2: `0.8854385228703315`
- Test regression MAE: `9.195824187486373`
- Test regression RMSE: `20.252420627911278`
- Test regression R2: `0.31107968767303074`