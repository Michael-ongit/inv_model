"""Score a refreshed full-history extract using the currently selected saved model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from pipeline import FEATURES, SNAPSHOT_DATE, build_features, load_and_clean


def score_open(data_dir: Path, output_dir: Path, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    config_path = output_dir / "selected_model.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No selected model config at {config_path}; bootstrap with src/run_analysis.py first.")
    selection = json.loads(config_path.read_text(encoding="utf-8"))
    model_path = output_dir / "models" / selection["file"]
    model = joblib.load(model_path)
    invoices, customers, _ = load_and_clean(data_dir, snapshot_date)
    features = build_features(invoices, customers, snapshot_date)
    open_rows = features[(features.payment_date.isna() | (features.payment_date > snapshot_date)) &
                         (features.amount > 0) & features.currency_known].copy()
    if open_rows.empty:
        scores = pd.DataFrame(columns=["invoice_id", "customer_id", "invoice_date", "due_date", "amount_usd",
                                       "region", "industry", "invoice_type", "credit_rating", "dispute_flag", "late_30_risk"])
        feature_export = pd.DataFrame(columns=FEATURES)
    else:
        open_rows["late_30_risk"] = model.predict_proba(open_rows[FEATURES])[:, 1]
        keep = ["invoice_id", "customer_id", "invoice_date", "due_date", "amount_usd", "region", "industry",
                "invoice_type", "credit_rating", "dispute_flag", "late_30_risk"]
        scores = open_rows.sort_values("late_30_risk", ascending=False)[keep]
        feature_export = open_rows[FEATURES]
    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "open_invoice_scores.csv", index=False)
    feature_export.to_csv(output_dir / "open_invoice_features.csv", index=False)
    metadata = {"snapshot_date": str(snapshot_date.date()), "selected_model": selection["label"],
                "model_file": model_path.name, "scored_open_invoices": int(len(scores)),
                "data_dir": str(data_dir.resolve())}
    (output_dir / "scoring_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Directory containing refreshed invoices.csv and customers.csv")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    parser.add_argument("--snapshot-date", type=lambda s: pd.Timestamp(s), default=pd.Timestamp.today().normalize(),
                        help="As-of date for open status and history (YYYY-MM-DD)")
    args = parser.parse_args()
    rows = score_open(args.data_dir, args.output_dir, args.snapshot_date)
    print(f"Scored {len(rows):,} open invoices using the saved selected model.")
