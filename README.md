# Late invoice payment risk

End-to-end project for ranking open invoices by their probability of being paid more than 30 days after the due date. Inputs are the supplied synthetic `invoices.csv` and `customers.csv`; the reviewer-only generator is not used.

## Set up and run

Use Python 3.10 or newer. Dependencies stay inside this repo's `.venv`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider -p no:tmpdir
.venv\Scripts\python.exe src\run_analysis.py
```

The runner writes audit logs, features, model comparisons, calibrated model files, current open-invoice scores, plots, explanations, hyperparameter results, the survival analysis, and handover documents under `outputs/`.

To use custom paths:

```powershell
.venv\Scripts\python.exe src\run_analysis.py --data-dir . --output-dir outputs
```

## Collections queue

Launch the read-only scoring page after running the pipeline:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

The page reads `outputs/open_invoice_scores.csv`, lets collectors choose a capacity percentage and region, displays the prioritized queue and principal, and downloads the filtered queue. It does not retrain models or make external system updates. Use `src/score_open.py` for weekly scoring; use `src/run_analysis.py` only for initial training or a validated refit.

## Weekly drift and retraining review

For a normal weekly refresh, place the latest full-history `invoices.csv` and `customers.csv` in a data directory, then score with the saved selected model (no refit):

```powershell
.venv\Scripts\python.exe src\score_open.py --data-dir path\to\weekly_data --snapshot-date 2026-11-07
```

This writes current `open_invoice_scores.csv` and `open_invoice_features.csv` while leaving the model and training reference unchanged. Then compare the refreshed features to the fitting-period reference:

```powershell
.venv\Scripts\python.exe src\drift_monitor.py --reference outputs\training_feature_reference.csv --current outputs\open_invoice_features.csv --state outputs\drift_state.json --report outputs\drift_history.csv
```

The monitor calculates PSI from reference-defined numeric quantile bins and categorical frequency tables. It raises a **retraining review** when at least two features remain above PSI 0.20 for two consecutive checks at least six days apart. It stores streaks in `drift_state.json` and appends feature scores to `drift_history.csv`. It does not count repeat runs within the same week. A changed training-reference hash resets old streaks after a refit. This is a review signal, not automatic retraining: wait for enough labeled payment outcomes to validate the new model before replacing the current one. PSI near 0.10 is moderate; 0.20 is treated as material drift. After retraining, run `src/run_analysis.py` with the newly labeled data to create a new selected model and reference distribution.

## Modeling decisions

- Target is 1 only when `(payment_date - due_date).days > 30`. An invoice unpaid at the 2026-10-31 snapshot has a censored, unknown outcome and is not labeled on-time.
- Exact duplicate invoice IDs are collapsed after currency spelling normalization. Non-positive amounts are credit notes or zero balances and are excluded from collector ranking. Unsupported/missing currency remains in the audit but is excluded from amount comparisons.
- Amounts are converted to USD with fixed illustrative rates: USD 1.00, EUR 1.08, GBP 1.27, INR 0.012. These are modeling assumptions, not accounting rates.
- Features are limited to invoice creation data. Customer history includes only records paid strictly before the current invoice date. `payment_date`, `days_past_due_at_payment`, identifiers, and target are excluded as predictors.
- The latest three invoice months form the final test set. Training labels must also have been paid before the test period began; earlier invoices paid later are excluded because their outcomes were not yet known. The latest mature pre-test window that contains both target classes is reserved for sigmoid calibration; the pipeline records its date range because delayed settlements can leave the newest training months with only one class. Earlier fit rows train the preprocessing and models.
- Hyperparameters for Gradient Boosting are chosen by mean PR-AUC over three expanding, month-aligned time folds inside the fit period. At each fold origin, only training labels paid before that origin are used. Imputation, scaling, encoding, and class weighting are refit within each fold. The final test period is not used to tune.
- The rule baseline flags C/D rating or disputed invoices. Logistic Regression uses balanced class weights. Gradient Boosting uses balanced sample weights. Both use scikit-learn pipelines that fit preprocessing only on their fitting period.
- The Cox survival model estimates time to payment and right-censors training invoices at the test origin; test/open invoices are followed through the snapshot. Its late-risk score is the estimated probability an invoice remains unpaid beyond due date + 30 days. Holdout discrimination uses settled test cases only, so it is censoring-biased and should be interpreted cautiously.
- Calibration and top-20% amount/precision/recall are evaluated on the time holdout. Region and industry recall is a within-group top-20% diagnostic, not a claim of equal selection rates.
- SHAP explains the selected classifier. The three local explanations identify high, middle, and low risk examples from that selected model.

## Artifacts

- `outputs/data_quality_log.csv`, `leakage_register.csv`, `audit_summary.json`, `scoring_metadata.json`
- `outputs/model_comparison.csv`, `hyperparameter_tuning.csv`, `survival_metrics.csv`
- `outputs/open_invoice_scores.csv`, `survival_open_invoice_scores.csv`, `models/*.joblib`, `survival_model.joblib`, `selected_model.json`
- `outputs/plots/` for calibration, SHAP, and survival plots
- `outputs/shap_driver_notes.csv`, `explanations/three_invoice_explanations.csv`, `group_recall.csv`
- `outputs/collections_summary.md`, `model_card.md`, and `fairness_summary.md`
- `notebooks/01_data_audit.ipynb` for interactive profiling

## Interpretation and limits

This is synthetic data and a single temporal holdout, not a production performance promise. Open invoice censoring, fixed FX assumptions, and changes in customer attributes over time limit generalization. Validate calibration, survival behavior, drift thresholds, group outcomes, and collector feedback using live history before operational use.
