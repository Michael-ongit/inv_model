"""Weekly PSI monitor with a consecutive-week retraining review trigger."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import CATEGORICAL, FEATURES


def _distribution(reference: pd.Series, current: pd.Series, categorical: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if categorical:
        ref = reference.astype("string").fillna("<MISSING>")
        cur = current.astype("string").fillna("<MISSING>")
        levels = sorted(set(ref.unique()) | set(cur.unique()))
        expected = ref.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
        actual = cur.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
        return expected, actual, [str(v) for v in levels]
    ref = pd.to_numeric(reference, errors="coerce")
    cur = pd.to_numeric(current, errors="coerce")
    finite = ref.dropna()
    if finite.empty:
        return np.array([1.]), np.array([1.]), ["all_missing"]
    edges = np.unique(np.quantile(finite, [0, .2, .4, .6, .8, 1]))
    if len(edges) < 2:
        edges = np.array([finite.iloc[0] - 1, finite.iloc[0] + 1])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_bins = pd.cut(ref, edges, include_lowest=True).astype("string").fillna("<MISSING>")
    cur_bins = pd.cut(cur, edges, include_lowest=True).astype("string").fillna("<MISSING>")
    levels = sorted(set(ref_bins.unique()) | set(cur_bins.unique()))
    expected = ref_bins.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
    actual = cur_bins.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
    return expected, actual, [str(v) for v in levels]


def population_stability_index(reference: pd.Series, current: pd.Series, categorical: bool = False) -> float:
    """Population Stability Index using reference-defined numeric quantile bins."""
    expected, actual, _ = _distribution(reference, current, categorical)
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES) - set(reference.columns) | set(FEATURES) - set(current.columns))
    if missing:
        raise ValueError(f"Missing model features in reference/current data: {missing}")
    rows = []
    for feature in FEATURES:
        psi = population_stability_index(reference[feature], current[feature], feature in CATEGORICAL)
        rows.append({"feature": feature, "psi": psi, "severity": "high" if psi >= .20 else "moderate" if psi >= .10 else "low"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def update_streaks(report: pd.DataFrame, prior: dict, threshold: float = .20,
                   consecutive_weeks: int = 2, min_features: int = 2) -> tuple[dict, dict]:
    streaks = dict(prior.get("feature_streaks", {}))
    high_now = set(report.loc[report.psi >= threshold, "feature"].astype(str))
    for feature in FEATURES:
        streaks[feature] = int(streaks.get(feature, 0) + 1) if feature in high_now else 0
    persistent = [feature for feature, streak in streaks.items() if streak >= consecutive_weeks]
    return {"feature_streaks": streaks}, {
        "high_drift_features_this_week": sorted(high_now),
        "persistent_high_drift_features": persistent,
        "retraining_review_recommended": len(persistent) >= min_features,
        "threshold": threshold,
        "consecutive_weeks_required": consecutive_weeks,
        "minimum_persistent_features": min_features,
    }


def reset_for_reference_change(prior: dict, reference_hash: str) -> tuple[dict, bool]:
    """Discard consecutive-week streaks when the fitted model reference changes."""
    old_hash = prior.get("reference_sha256")
    if old_hash != reference_hash:
        return {}, bool(prior)
    return prior, False


def run_monitor(reference_path: Path, current_path: Path, state_path: Path,
                report_path: Path, threshold: float = .20, consecutive_weeks: int = 2,
                min_features: int = 2, min_days_between_checks: int = 6) -> dict:
    reference, current = pd.read_csv(reference_path), pd.read_csv(current_path)
    report = compute_drift(reference, current)
    prior = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    prior, reference_changed = reset_for_reference_change(prior, reference_hash)
    now = datetime.now(timezone.utc).isoformat()
    last_counted = prior.get("last_checked_utc")
    counted = True
    if last_counted:
        elapsed_days = (datetime.fromisoformat(now) - datetime.fromisoformat(last_counted)).total_seconds() / 86400
        counted = elapsed_days >= min_days_between_checks
    if counted:
        new_state, decision = update_streaks(report, prior, threshold, consecutive_weeks, min_features)
        new_state["last_checked_utc"] = now
    else:
        new_state = prior
        high_now = sorted(report.loc[report.psi >= threshold, "feature"].astype(str))
        persistent = sorted(feature for feature, streak in prior.get("feature_streaks", {}).items()
                            if streak >= consecutive_weeks)
        decision = {"high_drift_features_this_week": high_now,
                    "persistent_high_drift_features": persistent,
                    "retraining_review_recommended": len(persistent) >= min_features,
                    "threshold": threshold,
                    "consecutive_weeks_required": consecutive_weeks,
                    "minimum_persistent_features": min_features}
    decision["counted_as_weekly_check"] = counted
    decision["minimum_days_between_counted_checks"] = min_days_between_checks
    decision["reference_changed"] = reference_changed
    new_state["reference_sha256"] = reference_hash
    state_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
    report.insert(0, "checked_utc", now)
    report.insert(1, "reference_sha256", reference_hash)
    report.to_csv(report_path, mode="a", header=not report_path.exists(), index=False)
    decision["checked_utc"] = now
    decision["max_psi"] = float(report.psi.max())
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/training_feature_reference.csv"))
    parser.add_argument("--current", type=Path, default=Path("outputs/open_invoice_features.csv"))
    parser.add_argument("--state", type=Path, default=Path("outputs/drift_state.json"))
    parser.add_argument("--report", type=Path, default=Path("outputs/drift_history.csv"))
    parser.add_argument("--threshold", type=float, default=.20)
    parser.add_argument("--consecutive-weeks", type=int, default=2)
    parser.add_argument("--min-features", type=int, default=2)
    parser.add_argument("--min-days-between-checks", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(run_monitor(args.reference, args.current, args.state, args.report,
                                 args.threshold, args.consecutive_weeks, args.min_features,
                                 args.min_days_between_checks), indent=2))
