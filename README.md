# Cost-Sensitive Mobile-Money Fraud Detection (Prototype)

A prototype fraud detector for mobile-money transactions, built on the synthetic
PaySim dataset. It focuses on honest evaluation: time-based validation, leakage
checks, and a decision threshold chosen by business cost instead of the default 0.5.

> **Note:** PaySim is synthetic. This is a learning prototype, not a validated
> system for real (e.g. Pakistani) mobile-money data.

## Approach
- Data: PaySim, filtered to TRANSFER and CASH_OUT (the only types with fraud).
  [~2.8M rows, ~8k frauds, fraud rate ~0.3%]
- Split: **time-based** on the `step` (hour) column: train (≤520), validation
  (521–620), test (>620). Test set used once, at the end.
- Models: Logistic Regression, Random Forest, XGBoost (class-weighted).
- Metrics: PR-AUC, precision, recall, F1, Precision@K. Accuracy is not used
  because fraud is very rare.

## Feature ablation (validation PR-AUC)
| Feature set | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Basic (type, amount, hour) | 0.108 | 0.373 | 0.389 |
| Pre-transaction balances (v2) | – | – | 0.995 |
| v2 without drain features | – | – | 0.949 |
| Post-transaction balances (leaky) | 0.746 | 1.000 | 0.999 |

**Leakage finding:** with post-transaction balance features, two columns
(`errorOrig`, `newbalanceOrig`) carried ~95% of XGBoost's feature importance and
scores reached ~1.0. These values are computed after the transaction, so I
excluded them. The final model uses only information available at scoring time.

## Cost-based threshold
Assumed (illustrative) costs: missed fraud = Rs. 10,000; false alarm = Rs. 200.
The threshold is chosen on validation to minimise total cost.

| Threshold | Missed frauds | False alarms | Cost (test) |
|---|---|---|---|
| 0.50 (default) | 5 | 33 | Rs. 56,600 |
| 0.03 (cost-based) | 1 | 43 | Rs. 18,600 |

Final model (XGBoost v2, test set): PR-AUC 0.997, precision 0.97, recall 0.999.

![Cost vs threshold](cost_vs_threshold.png)

## Limitations
- Synthetic data; PaySim's fraud (account-draining) is much simpler than real fraud.
- Costs are assumptions, not real business figures.
- No device, location or network information in this dataset.

## Next steps
Graph/temporal features, SHAP explanations, FastAPI scoring endpoint, drift monitoring.