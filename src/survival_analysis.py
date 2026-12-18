"""Cox proportional-hazards analysis for time to payment with snapshot censoring."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline import FEATURES, SNAPSHOT_DATE, make_preprocessor, metrics_at_capacity


def prepare_survival_observations(df: pd.DataFrame, snapshot: pd.Timestamp = SNAPSHOT_DATE) -> pd.DataFrame:
    """Build elapsed time and event indicator; unpaid rows are right-censored at snapshot."""
    result = df.copy()
    event = result.payment_date.notna() & (result.payment_date <= snapshot)
    observed_until = result.payment_date.where(event, snapshot)
    result["duration_days"] = (observed_until - result.invoice_date).dt.days.clip(lower=1)
    result["event_observed"] = event.astype("int8")
    return result[result.duration_days.notna() & (result.duration_days > 0)].copy()


def _late_survival_risk(cox: CoxPHFitter, x: pd.DataFrame, thresholds: np.ndarray) -> np.ndarray:
    baseline_curve = cox.baseline_survival_.iloc[:, 0]
    survival_at_threshold = np.interp(thresholds, baseline_curve.index.to_numpy(float),
                                      baseline_curve.to_numpy(float), left=1.0,
                                      right=float(baseline_curve.iloc[-1]))
    relative_hazard = np.exp(cox.predict_log_partial_hazard(x).to_numpy())
    return np.clip(np.power(survival_at_threshold, relative_hazard), 0, 1)


def fit_and_evaluate_survival(feature_table: pd.DataFrame, test_start: pd.Timestamp,
                              output_dir: Path) -> tuple[CoxPHFitter, pd.DataFrame]:
    """Fit a censored Cox model on earlier invoices; score time-to-payment risk in test."""
    population = feature_table[(feature_table.amount > 0) & feature_table.currency_known].copy()
    train_source = population[population.invoice_date < test_start].copy()
    test_source = population[population.invoice_date >= test_start].copy()
    # Labels/outcome histories for the training cohort must stop at the test origin.
    train = prepare_survival_observations(train_source, test_start - pd.Timedelta(days=1))
    test = prepare_survival_observations(test_source, SNAPSHOT_DATE)
    if len(train) < 100 or test.empty or train.event_observed.nunique() < 2:
        raise ValueError("Insufficient survival training/testing rows or event variation.")

    preprocessor = make_preprocessor()
    x_train = preprocessor.fit_transform(train[FEATURES])
    x_test = preprocessor.transform(test[FEATURES])
    names = preprocessor.get_feature_names_out()
    x_train = pd.DataFrame(x_train, columns=names, index=train.index)
    x_test = pd.DataFrame(x_test, columns=names, index=test.index)
    # Penalization handles correlated one-hot categories; constant columns add no signal.
    keep = x_train.nunique(dropna=False) > 1
    x_train = x_train.loc[:, keep]
    x_test = x_test.loc[:, keep]
    train_frame = x_train.copy()
    train_frame["duration_days"] = train.duration_days.astype(float)
    train_frame["event_observed"] = train.event_observed.astype(int)
    cox = CoxPHFitter(penalizer=.10)
    cox.fit(train_frame, duration_col="duration_days", event_col="event_observed", show_progress=False)

    test_threshold = (test.due_date + pd.Timedelta(days=30) - test.invoice_date).dt.days.clip(lower=1).to_numpy(float)
    # Late-30 risk is the probability the invoice remains unpaid after the due date + 30d.
    risk = _late_survival_risk(cox, x_test, test_threshold)
    test = test.copy()
    test["survival_late_30_risk"] = risk
    settled = test.payment_date.notna() & (test.payment_date <= SNAPSHOT_DATE) & test.late_30.notna()
    eval_rows = test.loc[settled].copy()
    y = eval_rows.late_30.astype(int).to_numpy()
    score = eval_rows.survival_late_30_risk.to_numpy()
    metrics = {"model": "Cox survival (censored time-to-payment)",
               **metrics_at_capacity(y, score, eval_rows.amount_usd.to_numpy()),
               "evaluation_rows_settled": int(len(eval_rows)),
               "survival_train_rows_including_censored": int(len(train)),
               "train_events": int(train.event_observed.sum()),
               "train_censored": int((1 - train.event_observed).sum()),
               "survival_test_rows_including_censored": int(len(test))}
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_dir / "survival_metrics.csv", index=False)
    test[["invoice_id", "customer_id", "invoice_date", "due_date", "duration_days",
          "event_observed", "late_30", "survival_late_30_risk"]].to_csv(
              output_dir / "survival_test_predictions.csv", index=False)
    open_rows = population[population.payment_date.isna() | (population.payment_date > SNAPSHOT_DATE)].copy()
    if len(open_rows):
        x_open = preprocessor.transform(open_rows[FEATURES])
        x_open = pd.DataFrame(x_open, columns=names, index=open_rows.index).loc[:, keep]
        open_thresholds = (open_rows.due_date + pd.Timedelta(days=30) - open_rows.invoice_date).dt.days.clip(lower=1).to_numpy(float)
        open_rows["survival_late_30_risk"] = _late_survival_risk(cox, x_open, open_thresholds)
        open_rows.sort_values("survival_late_30_risk", ascending=False)[
            ["invoice_id", "customer_id", "invoice_date", "due_date", "amount_usd", "survival_late_30_risk"]
        ].to_csv(output_dir / "survival_open_invoice_scores.csv", index=False)
    cox.summary.reset_index().to_csv(output_dir / "survival_coefficients.csv", index=False)
    joblib.dump({"model": cox, "preprocessor": preprocessor, "feature_columns": list(x_train.columns),
                 "snapshot_date": SNAPSHOT_DATE}, output_dir / "survival_model.joblib")
    fig, ax = plt.subplots(figsize=(7, 5))
    cox.baseline_survival_.plot(ax=ax, legend=False)
    ax.set(title="Cox model baseline probability of remaining unpaid", xlabel="Days since invoice date",
           ylabel="Probability invoice remains unpaid")
    fig.tight_layout(); fig.savefig(output_dir / "plots" / "survival_baseline.png", dpi=160); plt.close(fig)
    return cox, pd.DataFrame([metrics])
