"""Leakage-safe, expanding-window tuning for the gradient boosting model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight

from pipeline import FEATURES, make_pipeline


DEFAULT_CANDIDATES = [
    {"n_estimators": 80, "learning_rate": .05, "max_depth": 1, "min_samples_leaf": 20},
    {"n_estimators": 100, "learning_rate": .05, "max_depth": 2, "min_samples_leaf": 20},
    {"n_estimators": 120, "learning_rate": .10, "max_depth": 1, "min_samples_leaf": 30},
    {"n_estimators": 150, "learning_rate": .05, "max_depth": 2, "min_samples_leaf": 30},
]


def tune_gradient_boosting(train: pd.DataFrame, n_splits: int = 3,
                           candidates: list[dict] | None = None) -> tuple[dict, pd.DataFrame]:
    """Choose parameters by mean PR-AUC on forward-chaining folds only."""
    candidates = candidates or DEFAULT_CANDIDATES
    ordered = train.sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)
    months = np.sort(ordered.invoice_date.dt.to_period("M").unique())
    splitter = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for candidate_id, params in enumerate(candidates, start=1):
        fold_scores = []
        for fold, (fit_month_idx, valid_month_idx) in enumerate(splitter.split(months), start=1):
            fit_months, valid_months = months[fit_month_idx], months[valid_month_idx]
            periods = ordered.invoice_date.dt.to_period("M")
            fit_candidates = ordered.loc[periods.isin(fit_months)]
            valid = ordered.loc[periods.isin(valid_months)]
            validation_start = valid.invoice_date.min()
            # Only labels already paid by that fold's validation origin can train it.
            fit = fit_candidates[fit_candidates.payment_date < validation_start]
            y_fit = fit.late_30.astype(int).to_numpy()
            y_valid = valid.late_30.astype(int).to_numpy()
            if len(fit) < 100 or len(np.unique(y_fit)) < 2 or len(np.unique(y_valid)) < 2:
                raise ValueError(f"Fold {fold} has insufficient mature cases or target variation.")
            model = make_pipeline("gradient_boosting", params)
            weights = compute_sample_weight("balanced", y_fit)
            model.fit(fit[FEATURES], y_fit, model__sample_weight=weights)
            probabilities = model.predict_proba(valid[FEATURES])[:, 1]
            score = average_precision_score(y_valid, probabilities)
            fold_scores.append(float(score))
            rows.append({"candidate": candidate_id, "fold": fold,
                         "fit_end": fit.invoice_date.max().date().isoformat(),
                         "validation_start": valid.invoice_date.min().date().isoformat(),
                         "validation_end": valid.invoice_date.max().date().isoformat(),
                         "fit_rows": int(len(fit)),
                         "pr_auc": float(score), **params})
    detail = pd.DataFrame(rows)
    summary = detail.groupby("candidate", as_index=False).agg(mean_pr_auc=("pr_auc", "mean"),
                                                               std_pr_auc=("pr_auc", "std"))
    best_id = int(summary.sort_values(["mean_pr_auc", "candidate"], ascending=[False, True]).iloc[0].candidate)
    best_params = next(params for candidate_id, params in enumerate(candidates, start=1) if candidate_id == best_id)
    return best_params, detail.merge(summary, on="candidate", how="left")
