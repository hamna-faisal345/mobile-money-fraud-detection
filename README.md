# Cost-Sensitive Mobile-Money Fraud Detection (Prototype)

A fraud-flagging prototype for mobile-money transactions, built on the synthetic
PaySim dataset. The emphasis is on honest evaluation: time-based validation,
leakage checks, controlled feature experiments, a business-cost view of errors,
and per-transaction explanations.

> **Important:** PaySim is simulated data. This is a learning prototype, not a
> system validated on real (e.g. Pakistani) mobile-money transactions.

## Problem
Fraud is rare, so a model that flags nothing still looks "99.7% accurate".
The goal is to catch as much fraud as possible, keep false alarms manageable,
and be able to explain why a transaction was flagged.

## Data and setup
- Dataset: PaySim (Kaggle, "Synthetic Financial Datasets For Fraud Detection").
- Fraud only occurs in `TRANSFER` and `CASH_OUT`, so only these are used:
  [2,770,409 rows, X frauds, fraud rate X%].
- **Time-based split** on the `step` (hour) column: train ≤ 520, validation
  521–620, test > 620 (test contains 1,366 frauds). A random split would let the
  model learn from the future. The test set is used once, at the end.
- Metrics: PR-AUC (main), precision, recall, F1, Precision@K. Accuracy is not used.
- Download the data from Kaggle and place it at `data/paysim.csv`.

## Experiment 1: Leakage check (validation PR-AUC)
| Feature set | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Basic (type, amount, hour) | 0.108 | 0.373 | 0.389 |
| + post-transaction balances (leaky) | 0.746 | 1.000 | 0.999 |

With post-transaction balance features, two columns (`errorOrig`,
`newbalanceOrig`) carried ~95% of XGBoost's feature importance and scores were
near-perfect. These values are computed after the transaction is processed, so
they were **excluded**. Only information available at scoring time is used.

## Experiment 2: Pre-transaction balances
Adding legitimate pre-transaction balance features (e.g. "amount ≥ sender's
balance") reached validation PR-AUC ≈ 0.995, and 0.949 without the explicit
account-drain features. I did **not** use this as the final model: PaySim's fraud
nearly always empties the sender's account, a simulator pattern that real fraud is
unlikely to follow so cleanly, so these scores probably overstate real-world
performance.

## Experiment 3: Does account history help? (validation PR-AUC)
All history features use only transactions that occurred *before* the one being
scored (no leakage).

| Feature set | PR-AUC |
|---|---|
| A. Basic | 0.389 |
| B. Basic + receiver/sender history (4 features) | 0.533 |
| C. Basic + 24-hour window and gap features | 0.520 |
| D. Basic + history + window features | 0.522 |
| Basic + `dest_prev_tx` only | 0.532 |
| Basic + `dest_prev_unique_senders` only | 0.532 |
| Basic + `dest_prev_amount` only | 0.536 |
| Basic + `orig_prev_tx` only | 0.380 |
| **Basic + `new_receiver` only (final)** | **0.527** |

Findings:
- The gain comes from one signal: **fraud goes to receivers with no prior history**
  (66.5% of fraud vs 19.5% of normal transactions in validation).
- The receiver-history features overlap, so any one of them gives the same gain.
- Sender history did not help: almost every sender appears only once in PaySim.
- 24-hour window features added nothing beyond simple history.
- This is a per-account history effect, not evidence of fraud-ring or network
  structure. PaySim has no device IDs and little repeated structure.

The final model is the simplest one: **XGBoost on 4 features** (`is_transfer`,
`log_amount`, `hour`, `new_receiver`).

## Final result (test set, never used for tuning)
Assumed costs (illustrative, not real business figures): missed fraud = Rs. 10,000;
false alarm = Rs. 200.

| Threshold | Precision | Recall | F1 | Cost |
|---|---|---|---|---|
| 0.50 | 0.298 | 0.806 | 0.435 | Rs. 3,168,200 |
| 0.56 (chosen on validation) | 0.329 | 0.799 | 0.466 | Rs. 3,186,200 |

- Test PR-AUC: **0.678**. The model catches about 80% of fraud; about 1 in 3 alerts
  is a real fraud.
- With no model, all 1,366 frauds would be missed (Rs. 13.66M under the assumed
  costs), so the model cuts assumed cost by roughly 77%.
- The cost-based threshold made almost no difference here (the cost curve is flat
  around the optimum), so I do not claim a threshold improvement.
- Validation (0.527) and test (0.678) PR-AUC come from different time windows with
  different fraud mixes and are not directly comparable.

![Cost vs threshold](images/cost_vs_threshold.png)

## Explainability (SHAP)
SHAP shows how each feature pushed a transaction's score up or down. It explains the
model's prediction; it does not prove that anyone committed fraud.

![SHAP summary](images/shap_summary.png)

Example waterfall plots: a caught fraud, a false alarm and a missed fraud.

![Caught](images/shap_caught.png)
![False alarm](images/shap_falsealarm.png)
![Missed](images/shap_missed.png)

## Limitations
- Synthetic data; PaySim's fraud patterns are simpler than real fraud.
- Costs are assumptions.
- No device, location or network data, so graph-style detection could not be tested.
- Roughly 1 in 5 frauds is missed, and about 2 in 3 alerts are false alarms.
- The `new_receiver` feature needs a lookup of receiver history in any live system.

## Repository contents
- `notebook/01_eda.ipynb`: exploration, time-based split, models, leakage check, cost threshold
- `notebook/02_graph_features.ipynb`: history features, ablation, final model, SHAP
- `model.json`, `model_config.json`: trained final model, threshold and feature list
- `images/`: charts used above

## How to run
```
pip install -r requirements.txt
```
Place `paysim.csv` in `data/`, then run the notebooks in order.

## Next steps
FastAPI scoring endpoint with a receiver-history lookup, model card, drift monitoring.