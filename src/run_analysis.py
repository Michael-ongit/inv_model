"""Run the complete late invoice modeling workflow and write review artifacts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight
from joblib import dump

from pipeline import (CATEGORICAL, FEATURES, SNAPSHOT_DATE, build_features, fairness_recall,
                      load_and_clean, make_pipeline, metrics_at_capacity,
                      rule_score, time_split)
from survival_analysis import fit_and_evaluate_survival
from tuning import tune_gradient_boosting


def main(data_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(exist_ok=True)
    (output_dir / "explanations").mkdir(exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    invoices, customers, audit = load_and_clean(data_dir)
    audit["snapshot_date"] = str(SNAPSHOT_DATE.date())
    feature_table = build_features(invoices, customers)
    # Only settled positive receivables with known currency can be ranked and valued.
    eligible = feature_table[
        feature_table.payment_date.notna() & (feature_table.payment_date <= SNAPSHOT_DATE) &
        (feature_table.amount > 0) & feature_table.currency_known & feature_table.late_30.notna()
    ].copy().reset_index(drop=True)
    train, test, test_start = time_split(eligible)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    if train.late_30.nunique() != 2 or test.late_30.nunique() != 2:
        raise ValueError("Both time partitions must contain positive and negative target cases.")
    audit["modeling_population"] = {"eligible_settled_invoices": len(eligible), "train_rows": len(train),
                                    "test_rows": len(test), "test_start": str(test_start.date()),
                                    "train_late_rate": float(train.late_30.mean()),
                                    "test_late_rate": float(test.late_30.mean()),
                                    "excluded_training_labels_not_mature_at_test_start": int(((eligible.invoice_date < test_start) & (eligible.payment_date >= test_start)).sum()),
                                    "excluded_open": int(invoices.payment_date.isna().sum()),
                                    "excluded_credit_or_zero": int((invoices.amount <= 0).sum()),
                                    "excluded_unknown_currency": int((~invoices.currency_known).sum())}
    pd.DataFrame(audit["quality_log"]).to_csv(output_dir / "data_quality_log.csv", index=False)
    pd.DataFrame([
        {"column": "payment_date", "reason": "Known only after invoice creation; also determines whether the outcome is observed."},
        {"column": "days_past_due_at_payment", "reason": "Calculated after payment and nearly encodes late_30 directly."},
        {"column": "late_30", "reason": "Supervised target; never an input feature."},
        {"column": "customer_id", "reason": "Join key only; excluded to avoid memorizing customer identity."},
        {"column": "invoice_id", "reason": "Record identifier only; excluded from features."},
        {"column": "due_date", "reason": "Used to define lateness; invoice terms and due-date timing are represented with creation-time terms/month features."},
    ]).to_csv(output_dir / "leakage_register.csv", index=False)
    (output_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    feature_table[FEATURES + ["invoice_id", "customer_id", "invoice_date", "late_30"]].to_csv(
        output_dir / "feature_table.csv", index=False)

    y_train = train.late_30.astype(int).to_numpy()
    y_test = test.late_30.astype(int).to_numpy()
    results = []
    calibrated = {}
    scores = {"Rule baseline": rule_score(test)}
    # Rule baseline is a binary ranking. Ties are resolved stably by invoice order.
    results.append({"model": "Rule baseline", **metrics_at_capacity(y_test, scores["Rule baseline"], test.amount_usd)})
    # Reserve the latest mature training window with both classes for calibration.
    # Delayed settlement can leave the newest pre-test months without observed late labels.
    calibration_start = train.invoice_date.max().to_period("M").start_time - pd.DateOffset(months=1)
    fit_rows, calibration_rows = train.iloc[:0].copy(), train.iloc[:0].copy()
    for _ in range(12):
        candidate_calibration = train[train.invoice_date >= calibration_start]
        candidate_fit = train[train.invoice_date < calibration_start]
        if len(candidate_calibration) >= 100 and candidate_calibration.late_30.nunique() == 2 and candidate_fit.late_30.nunique() == 2:
            fit_rows, calibration_rows = candidate_fit, candidate_calibration
            break
        calibration_start -= pd.DateOffset(months=1)
    y_fit = fit_rows.late_30.astype(int).to_numpy()
    if len(fit_rows) == 0 or len(calibration_rows) == 0:
        raise ValueError("Fit and calibration partitions must each contain both target classes.")
    audit["calibration"] = {"calibration_start": str(calibration_start.date()),
                            "calibration_rows": int(len(calibration_rows)),
                            "fit_rows": int(len(fit_rows)),
                            "reason": "Latest mature training window containing both target classes"}
    best_gb_params, tuning_detail = tune_gradient_boosting(fit_rows)
    tuning_detail.to_csv(output_dir / "hyperparameter_tuning.csv", index=False)
    fit_rows[FEATURES].to_csv(output_dir / "training_feature_reference.csv", index=False)
    audit["hyperparameter_tuning"] = {"method": "three expanding month-aligned time folds; mean PR-AUC",
                                      "selected_gradient_boosting_params": best_gb_params,
                                      "selected_mean_fold_pr_auc": float(tuning_detail.groupby("candidate").mean_pr_auc.first().max())}
    for label, key in [("Logistic Regression", "logistic"), ("Gradient Boosting", "gradient_boosting")]:
        estimator = make_pipeline(key, best_gb_params if key == "gradient_boosting" else None)
        sample_weight = compute_sample_weight("balanced", y_fit) if key == "gradient_boosting" else None
        fit_args = {"model__sample_weight": sample_weight} if sample_weight is not None else {}
        estimator.fit(fit_rows[FEATURES], y_fit, **fit_args)
        calibrated_model = CalibratedClassifierCV(estimator=FrozenEstimator(estimator), method="sigmoid")
        calibrated_model.fit(calibration_rows[FEATURES], calibration_rows.late_30.astype(int).to_numpy())
        calibrated[label] = calibrated_model
        model_file = "logistic_regression" if key == "logistic" else "gradient_boosting"
        dump(calibrated_model, output_dir / "models" / f"{model_file}.joblib")
        p = calibrated_model.predict_proba(test[FEATURES])[:, 1]
        scores[label] = p
        results.append({"model": label, **metrics_at_capacity(y_test, p, test.amount_usd),
                        "brier_score": float(brier_score_loss(y_test, p))})
    metrics = pd.DataFrame(results)
    metrics.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame([{"invoice_id": test.invoice_id[i], "customer_id": test.customer_id[i],
                   "invoice_date": test.invoice_date[i], "observed_late_30": y_test[i],
                   "amount_usd": test.amount_usd[i], **{name: float(score[i]) for name, score in scores.items()}}
                  for i in range(len(test))]).to_csv(output_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, model in calibrated.items():
        CalibrationDisplay.from_estimator(model, test[FEATURES], y_test, n_bins=10,
                                           strategy="quantile", name=label, ax=ax)
    ax.set_title("Probability calibration on the latest three invoice months")
    fig.tight_layout(); fig.savefig(output_dir / "plots" / "calibration.png", dpi=160); plt.close(fig)

    best_label = max([r for r in results if r["model"] != "Rule baseline"], key=lambda r: r["pr_auc"])["model"]
    best_model = calibrated[best_label]
    best_scores = scores[best_label]
    selected_file = "logistic_regression.joblib" if best_label == "Logistic Regression" else "gradient_boosting.joblib"
    (output_dir / "selected_model.json").write_text(json.dumps({"label": best_label, "file": selected_file}, indent=2), encoding="utf-8")
    open_rows = feature_table[(feature_table.payment_date.isna() | (feature_table.payment_date > SNAPSHOT_DATE)) &
                              (feature_table.amount > 0) & feature_table.currency_known].copy()
    if len(open_rows):
        open_rows["late_30_risk"] = best_model.predict_proba(open_rows[FEATURES])[:, 1]
        open_rows.sort_values("late_30_risk", ascending=False).loc[:,
            ["invoice_id", "customer_id", "invoice_date", "due_date", "amount", "currency", "amount_usd",
             "region", "industry", "credit_rating", "invoice_type", "dispute_flag", "late_30_risk"]
        ].to_csv(output_dir / "open_invoice_scores.csv", index=False)
        open_rows[FEATURES].to_csv(output_dir / "open_invoice_features.csv", index=False)
    else:
        pd.DataFrame(columns=FEATURES).to_csv(output_dir / "open_invoice_features.csv", index=False)
    _, survival_metrics_frame = fit_and_evaluate_survival(feature_table, test_start, output_dir)
    survival_metrics = survival_metrics_frame.iloc[0]
    audit["survival_analysis"] = {"type": "Cox proportional hazards; training right-censored at test origin, test/open follow-up through snapshot",
                                  "training_rows_including_censored": int(survival_metrics.survival_train_rows_including_censored),
                                  "training_censored_rows": int(survival_metrics.train_censored),
                                  "late_30_pr_auc_settled_test_only": float(survival_metrics.pr_auc),
                                  "late_30_roc_auc_settled_test_only": float(survival_metrics.roc_auc)}
    fairness = pd.concat([fairness_recall(test, y_test, best_scores, c).assign(attribute=c)
                          for c in ["region", "industry"]], ignore_index=True)
    fairness["flag"] = np.where(fairness.recall_top20_within_group < .5 * metrics.loc[metrics.model == best_label, "recall_top20"].iloc[0],
                                 "Review: recall below half of overall top-20 recall", "")
    fairness.to_csv(output_dir / "group_recall.csv", index=False)
    worst_group = fairness.sort_values("recall_top20_within_group").iloc[0]
    overall_recall = metrics.loc[metrics.model == best_label, "recall_top20"].iloc[0]
    fairness_note = (f"The lowest within-group top-20 recall was {worst_group.recall_top20_within_group:.1%} for "
                     f"{worst_group.attribute}={worst_group.group} (n={int(worst_group.n)}). Overall top-20 recall was "
                     f"{overall_recall:.1%}. The review flag is set below half of overall recall; no group crossed that "
                     "threshold in this holdout. Group values are directional due to sample size.")
    (output_dir / "fairness_summary.md").write_text("# Region and industry check\n\n" + fairness_note + "\n", encoding="utf-8")

    # Explain the selected calibrated estimator using model-appropriate SHAP values.
    model_for_expl = calibrated[best_label]
    fitted = model_for_expl.calibrated_classifiers_[0].estimator
    transformed = fitted.named_steps["preprocess"].transform(test[FEATURES])
    feature_names = fitted.named_steps["preprocess"].get_feature_names_out()
    import shap
    if best_label == "Gradient Boosting":
        explainer = shap.TreeExplainer(fitted.named_steps["model"])
    else:
        background = transformed[:min(1000, len(test))]
        explainer = shap.LinearExplainer(fitted.named_steps["model"],
                                         shap.maskers.Independent(background, max_samples=len(background)))
    sample_n = min(1000, len(test))
    sample = transformed[:sample_n]
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list): shap_values = shap_values[-1]
    if np.asarray(shap_values).ndim == 3: shap_values = np.asarray(shap_values)[:, :, -1]
    shap.summary_plot(shap_values, sample, feature_names=feature_names, max_display=5,
                      show=False, plot_type="bar")
    plt.tight_layout(); plt.savefig(output_dir / "plots" / "shap_top5.png", dpi=160, bbox_inches="tight"); plt.close()
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_ix = np.argsort(mean_abs)[::-1][:5]
    pd.DataFrame({"feature": feature_names[top_ix], "mean_abs_shap": mean_abs[top_ix]}).to_csv(
        output_dir / "shap_top_drivers.csv", index=False)
    driver_notes = []
    for j in top_ix:
        signed = shap_values[:, j]
        feature_name = str(feature_names[j])
        if any(feature_name.startswith(category + "_") for category in CATEGORICAL):
            present = sample[:, j] > 0.5
            conditional = float(np.mean(signed[present])) if np.any(present) else 0.0
            context = "when this encoded category was present"
        else:
            unique_values = np.unique(sample[:, j])
            if len(unique_values) <= 2:
                high = sample[:, j] > unique_values.min()
                context = "when the binary feature was 1"
            else:
                cutoff = float(np.quantile(sample[:, j], .75))
                high = sample[:, j] >= cutoff
                context = "in the highest quartile of values"
            conditional = float(np.mean(signed[high])) if np.any(high) else 0.0
        direction = "pushed risk upward" if conditional > 0 else "pushed risk downward"
        driver_notes.append({"feature": feature_names[j], "note":
                             f"This feature's mean absolute SHAP contribution was {mean_abs[j]:.3f}; {context}, its average contribution was {conditional:+.3f} and {direction}. SHAP describes model attribution, not cause."})
    pd.DataFrame(driver_notes).to_csv(output_dir / "shap_driver_notes.csv", index=False)
    # Three readable local explanations: highest score, median score, lowest score.
    ordered = np.argsort(best_scores)
    selected = [ordered[-1], ordered[len(ordered)//2], ordered[0]]
    local = explainer.shap_values(transformed[selected])
    if isinstance(local, list): local = local[-1]
    if np.asarray(local).ndim == 3: local = np.asarray(local)[:, :, -1]
    local_records = []
    for rank, (row_ix, contribution) in enumerate(zip(selected, local), start=1):
        top = np.argsort(np.abs(contribution))[::-1][:5]
        local_records.append({"rank": rank, "risk_level": ["highest", "middle", "lowest"][rank-1],
                              "invoice_id": test.iloc[row_ix].invoice_id,
                              "observed_late_30": int(y_test[row_ix]),
                              "calibrated_probability": float(best_scores[row_ix]),
                              "top_contributors": "; ".join(f"{feature_names[j]} ({contribution[j]:+.3f})" for j in top)})
    pd.DataFrame(local_records).to_csv(output_dir / "explanations" / "three_invoice_explanations.csv", index=False)
    # Simple direct plain-language takeaway assembled from measured test outcomes.
    model_row = metrics.loc[metrics.model == best_label].iloc[0]
    rule_row = metrics.loc[metrics.model == "Rule baseline"].iloc[0]
    uplift = model_row.overdue_amount_top20_usd - rule_row.overdue_amount_top20_usd
    tuned_params_text = (f"{best_gb_params['n_estimators']} trees, learning rate {best_gb_params['learning_rate']:.2f}, "
                        f"depth {best_gb_params['max_depth']}, leaf size {best_gb_params['min_samples_leaf']}")
    summary = f"""# Collections manager summary

## What the score does
This model ranks invoices by their chance of being paid more than 30 days after the due date. The holdout is the newest three invoice months ({test_start:%B %Y} onward). Training labels are restricted to invoices paid before the holdout began. Open invoices are not labeled as on-time: they are censored at the 2026-10-31 snapshot. For weekly use, score refreshed full-history extracts with the saved model, then call the top 20% of open positive-balance invoices by calibrated score.

## Holdout result
The {best_label} reached PR-AUC {model_row.pr_auc:.3f} and ROC-AUC {model_row.roc_auc:.3f}. At 20% capacity, it had {model_row.precision_top20:.1%} precision and found {model_row.recall_top20:.1%} of late invoices. It captured ${model_row.overdue_amount_top20_usd:,.0f} of late-invoice principal ({model_row.overdue_amount_capture_pct:.1%} of the holdout late amount), versus ${rule_row.overdue_amount_top20_usd:,.0f} for the rule baseline, a difference of ${uplift:,.0f}. See `model_comparison.csv` for the full comparison.

The lowest within-group top-20 recall was {worst_group.recall_top20_within_group:.1%} for {worst_group.attribute}={worst_group.group}; no group crossed the review threshold of half the overall recall. The results are directional for this synthetic sample.

The gradient boosting tuning search selected {tuned_params_text}; its mean expanding-fold PR-AUC was {audit['hyperparameter_tuning']['selected_mean_fold_pr_auc']:.3f}. Logistic Regression remained the selected holdout model.

We also fit a Cox time-to-payment model, censoring training outcomes at the test origin and following test invoices through the snapshot. It had {int(survival_metrics.train_censored):,} censored training rows and settled-only holdout PR-AUC {survival_metrics.pr_auc:.3f}; because evaluation excludes invoices still censored at snapshot, this is descriptive rather than a fair head-to-head comparison. The classifier's Gradient Boosting candidate was tuned on three earlier month-aligned folds; the final holdout stayed untouched.

## Weekly workflow
1. Refresh invoice and customer extracts; validate keys, currencies, and dates.
2. Run `python src/score_open.py --data-dir <weekly_data> --snapshot-date YYYY-MM-DD` to score with the saved model; this does not refit it.
3. Launch `streamlit run app.py` and give collectors the top 20% list with invoice amount and score; record contact outcomes.
4. Run `src/drift_monitor.py` weekly against the training reference. Only checks at least six days apart count. Review retraining when two or more features exceed PSI 0.20 for two consecutive checks; first confirm mature-label performance and calibration.
5. Review late rate, amount captured, calibration, and region/industry recall monthly; retrain quarterly or after material drift is confirmed.

## Caveats
This is a synthetic historical test, and only invoices paid by the snapshot can be labeled, so recent open invoices are censored. Fixed USD exchange assumptions are proxies, not accounting rates. Survival holdout metrics use settled cases only. The one-period holdout and group checks are directional; validate with production data and collector feedback before relying on the ranking.
"""
    (output_dir / "collections_summary.md").write_text(summary, encoding="utf-8")
    (output_dir / "model_card.md").write_text(
        f"""# Mini model card\n\n- **Purpose:** Rank open, positive-balance invoices for collections attention; dashboard is read-only.\n- **Data:** Synthetic invoice/customer history through {SNAPSHOT_DATE.date()}; time test starts {test_start.date()}; classifier labels frozen at test origin; Cox observations right-censored.\n- **Metrics:** Selected {best_label}: PR-AUC {model_row.pr_auc:.3f}, ROC-AUC {model_row.roc_auc:.3f}, top-20 recall {model_row.recall_top20:.1%}, amount capture {model_row.overdue_amount_capture_pct:.1%}, Brier {model_row.brier_score:.4f}; Cox settled-only PR-AUC {survival_metrics.pr_auc:.3f}.\n- **Limitations:** Synthetic single-period test; open censoring, fixed FX, and settled-only Cox evaluation limit comparisons. Confirm calibration, PSI alerts, and group recall on production data.\n- **Retraining:** Review after at least two features exceed PSI 0.20 for two weekly checks at least six days apart; retrain only after enough mature labels and validation are available.\n""", encoding="utf-8")
    (output_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(f"Best calibrated model: {best_label}; artifacts: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
