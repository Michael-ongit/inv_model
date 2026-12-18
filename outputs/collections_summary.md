# Collections manager summary

## What the score does
This model ranks invoices by their chance of being paid more than 30 days after the due date. The holdout is the newest three invoice months (July 2026 onward). Training labels are restricted to invoices paid before the holdout began. Open invoices are not labeled as on-time: they are censored at the 2026-10-31 snapshot. For weekly use, score refreshed full-history extracts with the saved model, then call the top 20% of open positive-balance invoices by calibrated score.

## Holdout result
The Logistic Regression reached PR-AUC 0.311 and ROC-AUC 0.706. At 20% capacity, it had 31.2% precision and found 45.3% of late invoices. It captured $691,180 of late-invoice principal (49.2% of the holdout late amount), versus $529,209 for the rule baseline, a difference of $161,971. See `model_comparison.csv` for the full comparison.

The lowest within-group top-20 recall was 37.0% for industry=Logistics; no group crossed the review threshold of half the overall recall. The results are directional for this synthetic sample.

The gradient boosting tuning search selected 120 trees, learning rate 0.10, depth 1, leaf size 30; its mean expanding-fold PR-AUC was 0.514. Logistic Regression remained the selected holdout model.

We also fit a Cox time-to-payment model, censoring training outcomes at the test origin and following test invoices through the snapshot. It had 1,487 censored training rows and settled-only holdout PR-AUC 0.293; because evaluation excludes invoices still censored at snapshot, this is descriptive rather than a fair head-to-head comparison. The classifier's Gradient Boosting candidate was tuned on three earlier month-aligned folds; the final holdout stayed untouched.

## Weekly workflow
1. Refresh invoice and customer extracts; validate keys, currencies, and dates.
2. Run `python src/score_open.py --data-dir <weekly_data> --snapshot-date YYYY-MM-DD` to score with the saved model; this does not refit it.
3. Launch `streamlit run app.py` and give collectors the top 20% list with invoice amount and score; record contact outcomes.
4. Run `src/drift_monitor.py` weekly against the training reference. Only checks at least six days apart count. Review retraining when two or more features exceed PSI 0.20 for two consecutive checks; first confirm mature-label performance and calibration.
5. Review late rate, amount captured, calibration, and region/industry recall monthly; retrain quarterly or after material drift is confirmed.

## Caveats
This is a synthetic historical test, and only invoices paid by the snapshot can be labeled, so recent open invoices are censored. Fixed USD exchange assumptions are proxies, not accounting rates. Survival holdout metrics use settled cases only. The one-period holdout and group checks are directional; validate with production data and collector feedback before relying on the ranking.
