import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import FEATURES, add_point_in_time_history, define_target, deduplicate_invoices, time_split
from drift_monitor import update_streaks, population_stability_index, reset_for_reference_change
from survival_analysis import prepare_survival_observations


def test_target_uses_strictly_more_than_30_days():
    inv = pd.DataFrame({
        "invoice_id": ["a", "b", "c"], "customer_id": ["x"] * 3,
        "invoice_date": ["2025-01-01"] * 3, "due_date": ["2025-01-01"] * 3,
        "amount": [1, 1, 1], "currency": ["USD"] * 3,
        "invoice_type": ["Standard"] * 3, "dispute_flag": [0] * 3,
        "payment_date": ["2025-01-31", "2025-02-01", None],
        "days_past_due_at_payment": [30, 31, np.nan],
    })
    inv["due_date"] = pd.to_datetime(inv.due_date)
    inv["payment_date"] = pd.to_datetime(inv.payment_date)
    target = define_target(inv)
    assert target.iloc[0] == 0
    assert target.iloc[1] == 1
    assert pd.isna(target.iloc[2])


def test_deduplication_keeps_one_row_per_invoice():
    rows = pd.DataFrame({"invoice_id": ["a", "a"], "customer_id": ["x", "x"],
        "invoice_date": ["2025-01-01"] * 2, "due_date": ["2025-02-01"] * 2,
        "amount": [100, 100], "currency": ["USD", "usd "], "invoice_type": ["Standard"] * 2,
        "dispute_flag": [0, 0], "payment_date": ["2025-02-01"] * 2,
        "days_past_due_at_payment": [0, 0]})
    cleaned = deduplicate_invoices(rows)
    assert len(cleaned) == 1
    assert cleaned.invoice_id.is_unique


def test_history_ignores_payments_after_invoice_creation():
    frame = pd.DataFrame({
        "invoice_id": ["earlier-paid", "later-paid", "current"],
        "customer_id": ["x"] * 3,
        "invoice_date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01"]),
        "due_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-02-10"]),
        "payment_date": pd.to_datetime(["2025-01-10", "2025-02-15", None]),
        "late_30": [0.0, 1.0, np.nan],
    })
    got = add_point_in_time_history(frame).set_index("invoice_id")
    assert got.loc["current", "prior_invoice_count"] == 1
    assert got.loc["current", "prior_late_rate"] == 0


def test_same_day_payment_is_not_prior_history():
    frame = pd.DataFrame({"invoice_id": ["paid", "current"], "customer_id": ["x", "x"],
        "invoice_date": pd.to_datetime(["2025-01-01", "2025-01-10"]),
        "due_date": pd.to_datetime(["2025-01-01", "2025-02-10"]),
        "payment_date": pd.to_datetime(["2025-01-10", None]), "late_30": [0.0, np.nan]})
    got = add_point_in_time_history(frame).set_index("invoice_id")
    assert got.loc["current", "prior_invoice_count"] == 0


def test_survival_observation_right_censors_open_invoice():
    frame = pd.DataFrame({
        "invoice_date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
        "payment_date": pd.to_datetime(["2025-01-11", None]),
    })
    got = prepare_survival_observations(frame, pd.Timestamp("2025-01-31"))
    assert got.duration_days.tolist() == [10, 30]
    assert got.event_observed.tolist() == [1, 0]


def test_psi_detects_numeric_distribution_shift():
    reference = pd.Series(np.arange(100))
    current = pd.Series(np.arange(100, 200))
    assert population_stability_index(reference, current) > .2


def test_retraining_trigger_requires_two_consecutive_weeks():
    report = pd.DataFrame({"feature": FEATURES, "psi": [.3, .25] + [0.] * (len(FEATURES) - 2)})
    state1, decision1 = update_streaks(report, {})
    state2, decision2 = update_streaks(report, state1)
    assert decision1["retraining_review_recommended"] is False
    assert decision2["retraining_review_recommended"] is True


def test_retraining_reference_change_resets_old_drift_streaks():
    state, changed = reset_for_reference_change({"reference_sha256": "old", "feature_streaks": {"amount_usd": 3}}, "new")
    assert changed is True
    assert state == {}


def test_time_split_excludes_training_labels_not_known_at_test_origin():
    frame = pd.DataFrame({
        "invoice_date": pd.to_datetime(["2025-01-05", "2025-02-05", "2025-02-20",
                                        "2025-03-05", "2025-04-05", "2025-05-05"]),
        "payment_date": pd.to_datetime(["2025-02-05", "2025-03-10", "2025-02-28",
                                        "2025-04-05", "2025-04-20", "2025-05-20"]),
    })
    train, test, test_start = time_split(frame)
    assert test_start == pd.Timestamp("2025-03-01")
    assert (train.payment_date < test_start).all()
    assert (test.invoice_date >= test_start).all()
    assert len(train) == 2
