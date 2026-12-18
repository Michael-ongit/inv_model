# Mini model card

- **Purpose:** Rank open, positive-balance invoices for collections attention; dashboard is read-only.
- **Data:** Synthetic invoice/customer history through 2026-10-31; time test starts 2026-07-01; classifier labels frozen at test origin; Cox observations right-censored.
- **Metrics:** Selected Logistic Regression: PR-AUC 0.311, ROC-AUC 0.706, top-20 recall 45.3%, amount capture 49.2%, Brier 0.1194; Cox settled-only PR-AUC 0.293.
- **Limitations:** Synthetic single-period test; open censoring, fixed FX, and settled-only Cox evaluation limit comparisons. Confirm calibration, PSI alerts, and group recall on production data.
- **Retraining:** Review after at least two features exceed PSI 0.20 for two weekly checks at least six days apart; retrain only after enough mature labels and validation are available.
