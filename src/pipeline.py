"""Data preparation, point-in-time features, modeling, and evaluation."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAPSHOT_DATE = pd.Timestamp("2026-10-31")
FX_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
LEAKAGE_COLUMNS = ["payment_date", "days_past_due_at_payment", "late_30"]
CATEGORICAL = ["invoice_type", "industry", "region", "credit_rating"]
NUMERIC = ["amount_usd", "payment_terms_days", "dispute_flag", "month_end",
           "customer_tenure_years", "prior_invoice_count", "prior_late_rate",
           "prior_avg_days_late"]
FEATURES = CATEGORICAL + NUMERIC


def deduplicate_invoices(invoices: pd.DataFrame) -> pd.DataFrame:
    """Keep one business record per invoice ID, preserving first source occurrence."""
    return invoices.drop_duplicates("invoice_id", keep="first").copy()


def define_target(invoices: pd.DataFrame, snapshot_date: pd.Timestamp = SNAPSHOT_DATE) -> pd.Series:
    """Return late_30: >30 days late; unpaid or after-snapshot outcomes are censored."""
    paid_by_snapshot = invoices.payment_date.notna() & (invoices.payment_date <= snapshot_date)
    return pd.Series(np.where(paid_by_snapshot,
                              ((invoices.payment_date - invoices.due_date).dt.days > 30).astype("int8"),
                              np.nan), index=invoices.index, name="late_30")


def load_and_clean(data_dir: str | Path, snapshot_date: pd.Timestamp = SNAPSHOT_DATE) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load source tables, normalize known quality issues, and log impacts."""
    data_dir = Path(data_dir)
    inv = pd.read_csv(data_dir / "invoices.csv")
    cust = pd.read_csv(data_dir / "customers.csv")
    source_shapes = {"invoices": list(inv.shape), "customers": list(cust.shape)}
    log: list[dict] = []

    def record(issue: str, count: int, action: str, reason: str) -> None:
        log.append({"issue": issue, "rows_affected": int(count), "action": action, "why": reason})

    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["due_date"] = pd.to_datetime(inv["due_date"], errors="coerce")
    inv["payment_date"] = pd.to_datetime(inv["payment_date"], errors="coerce")
    cust["customer_since"] = pd.to_datetime(cust["customer_since"], errors="coerce")
    record("Non-canonical currency spelling", inv.currency.astype("string").str.strip().ne("USD").where(inv.currency.astype("string").str.strip().str.lower().eq("usd"), False).sum(),
           "Strip whitespace and uppercase currency codes", "Equivalent USD spellings need one canonical code for conversion.")
    inv["currency"] = inv["currency"].astype("string").str.strip().str.upper()
    raw_region = cust.region.astype("string")
    noncanonical_region = raw_region.notna() & (raw_region.str.strip() != "North America") & raw_region.str.upper().eq("NORTH AMERICA")
    record("Non-canonical region casing", noncanonical_region.sum(), "Standardize North America casing", "Consistent labels prevent a duplicate category.")
    cust["region"] = cust["region"].astype("string").str.strip().str.upper().replace(
        {"NORTH AMERICA": "NORTH AMERICA", "NORTH  AMERICA": "NORTH AMERICA"})
    cust["region"] = cust["region"].replace({"NORTH AMERICA": "North America", "EMEA": "EMEA", "APAC": "APAC", "LATAM": "LATAM"})
    for col in ["industry", "credit_rating"]:
        cust[col] = cust[col].astype("string").str.strip().str.upper()
        cust[col] = cust[col].replace({"MANUFACTURING": "Manufacturing", "TECHNOLOGY": "Technology",
                                       "LOGISTICS": "Logistics", "HEALTHCARE": "Healthcare",
                                       "RETAIL": "Retail", "ENERGY": "Energy",
                                       "A": "A", "B": "B", "C": "C", "D": "D"})
    # sklearn imputers expect np.nan/object missing values rather than pandas.NA.
    for col in ["industry", "region", "credit_rating"]:
        cust[col] = cust[col].astype(object).where(cust[col].notna(), np.nan)

    dupmask = inv.duplicated("invoice_id", keep="first")
    record("Duplicate invoice_id rows", dupmask.sum(), "Keep first row after currency normalization", "Invoice identifiers are the business key; duplicate copies would overweight records.")
    inv = deduplicate_invoices(inv)
    bad_currency = ~inv.currency.isin(FX_TO_USD)
    record("Missing or unsupported currency", bad_currency.sum(), "Keep rows; set normalized amount missing for imputation and exclude from amount-value totals", "No defensible FX assumption exists for unknown currencies.")
    record("Non-positive amounts / credit notes", (inv.amount <= 0).sum(), "Exclude from collector ranking and amount-capture evaluation; preserve in the audit table", "Credit notes and zero balances are not chaseable receivables.")
    record("Missing customer region", cust.region.isna().sum(), "Retain as missing category for pipeline imputation", "The source does not support reliable inference of region.")
    record("Missing customer credit rating", cust.credit_rating.isna().sum(), "Retain as missing category for pipeline imputation; baseline does not assume risk", "Avoid inventing a credit rating.")
    record("Open invoices at snapshot", (inv.payment_date.isna() | (inv.payment_date > snapshot_date)).sum(), "Exclude from supervised labels; retain separately for scoring only when open and chaseable", "Their eventual payment outcomes are censored/unknown at the snapshot.")
    record("Negative days past due values", (inv.days_past_due_at_payment < 0).sum(), "Keep as valid early-payment outcomes; target is based on dated payment and due date", "Negative means early payment, not invalid data.")
    inv["currency_known"] = inv.currency.isin(FX_TO_USD)
    inv["amount_usd"] = inv.amount * inv.currency.map(FX_TO_USD)
    inv["late_30"] = define_target(inv, snapshot_date)
    # Preserve canonicalized customer values and ensure keys are unique before joining.
    cust = cust.drop_duplicates("customer_id", keep="first")
    return inv, cust, {"source_shapes": source_shapes,
                       "clean_shapes": {"invoices": list(inv.shape), "customers": list(cust.shape)},
                       "quality_log": log}


def add_point_in_time_history(invoices: pd.DataFrame, snapshot_date: pd.Timestamp = SNAPSHOT_DATE) -> pd.DataFrame:
    """Attach customer outcomes from invoices paid strictly before this invoice date."""
    df = invoices.sort_values(["invoice_date", "invoice_id"]).copy()
    result = np.zeros((len(df), 3), dtype=float)
    # Build history per customer. Same-day invoices do not observe each other.
    for _, positions in df.groupby("customer_id", sort=False).indices.items():
        idx = np.asarray(positions)
        sub = df.iloc[idx]
        # Query by actual payment date, not invoice date: a prior invoice paid
        # after the current invoice was created is still future information.
        paid = sub[sub.payment_date.notna() & (sub.payment_date <= snapshot_date)].sort_values("payment_date")
        pay_ns = paid.payment_date.astype("int64").to_numpy()
        c_n = np.arange(1, len(paid) + 1, dtype=float)
        c_late = np.cumsum(paid.late_30.to_numpy(dtype=float))
        paid_late_days = (paid.payment_date - paid.due_date).dt.days.clip(lower=0).to_numpy(dtype=float)
        c_days = np.cumsum(paid_late_days)
        # Strictly earlier payment dates only; same-day outcomes are unavailable.
        cutoffs = np.searchsorted(pay_ns, sub.invoice_date.astype("int64").to_numpy(), side="left")
        counts = np.where(cutoffs > 0, c_n[np.maximum(cutoffs - 1, 0)], 0)
        lates = np.where(cutoffs > 0, c_late[np.maximum(cutoffs - 1, 0)], 0)
        days = np.where(cutoffs > 0, c_days[np.maximum(cutoffs - 1, 0)], 0)
        result[idx, 0] = counts
        result[idx, 1] = np.divide(lates, counts, out=np.zeros_like(lates), where=counts > 0)
        result[idx, 2] = np.divide(days, counts, out=np.zeros_like(days), where=counts > 0)
    df["prior_invoice_count"] = result[:, 0]
    df["prior_late_rate"] = result[:, 1]
    df["prior_avg_days_late"] = result[:, 2]
    return df.sort_index()


def build_features(invoices: pd.DataFrame, customers: pd.DataFrame,
                   snapshot_date: pd.Timestamp = SNAPSHOT_DATE) -> pd.DataFrame:
    df = invoices.merge(customers, on="customer_id", how="left", validate="many_to_one")
    df["month_end"] = (df.invoice_date.dt.is_month_end).astype("int8")
    df["customer_tenure_years"] = ((df.invoice_date - df.customer_since).dt.days / 365.25).clip(lower=0)
    df = add_point_in_time_history(df, snapshot_date)
    # Feature schema is intentionally restricted to creation-time attributes.
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    test_start = df.invoice_date.max().to_period("M").start_time - pd.DateOffset(months=2)
    # Freeze model training at the start of the holdout: labels paid on/after
    # that date were not knowable when the test period began.
    train = df[(df.invoice_date < test_start) & (df.payment_date < test_start)].copy()
    test = df[(df.invoice_date >= test_start) & (df.payment_date <= SNAPSHOT_DATE)].copy()
    return train, test, test_start


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
                             remainder="drop", verbose_feature_names_out=False)


def make_pipeline(model: str, model_params: dict | None = None) -> Pipeline:
    prep = make_preprocessor()
    if model == "logistic":
        estimator = LogisticRegression(class_weight="balanced", max_iter=1500, random_state=42)
    elif model == "gradient_boosting":
        params = {"n_estimators": 120, "learning_rate": .05, "max_depth": 2,
                  "min_samples_leaf": 20, "random_state": 42}
        params.update(model_params or {})
        estimator = GradientBoostingClassifier(**params)
    else:
        raise ValueError(model)
    return Pipeline([("preprocess", prep), ("model", estimator)])


def top_fraction_mask(scores, fraction=.20):
    n = max(1, int(np.ceil(len(scores) * fraction)))
    return np.argsort(-np.asarray(scores), kind="stable")[:n]


def metrics_at_capacity(y, scores, amounts, fraction=.20) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
    y = np.asarray(y, dtype=int); scores = np.asarray(scores, dtype=float); amounts = np.asarray(amounts, dtype=float)
    ix = top_fraction_mask(scores, fraction)
    captured = float(np.where(y[ix] == 1, amounts[ix], 0).sum())
    all_late_amount = float(np.where(y == 1, amounts, 0).sum())
    return {"pr_auc": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "precision_top20": float(y[ix].mean()),
            "recall_top20": float(y[ix].sum() / max(1, y.sum())),
            "overdue_amount_top20_usd": captured,
            "overdue_amount_total_usd": all_late_amount,
            "overdue_amount_capture_pct": float(captured / max(1, all_late_amount))}


def rule_score(df: pd.DataFrame) -> np.ndarray:
    return ((df.credit_rating.astype("string").str.upper().isin(["C", "D"])) | (df.dispute_flag == 1)).astype(float).to_numpy()


def fairness_recall(df: pd.DataFrame, y, scores, group_col: str, fraction=.20) -> pd.DataFrame:
    from sklearn.metrics import recall_score
    out = []
    group_values = df[group_col].astype(object).where(df[group_col].notna(), "Missing")
    for group, idx in df.groupby(group_values, dropna=False).groups.items():
        loc = df.index.get_indexer(idx)
        if len(loc) < 20 or np.asarray(y)[loc].sum() == 0: continue
        chosen_local = top_fraction_mask(np.asarray(scores)[loc], fraction)
        pred = np.zeros(len(loc), dtype=int); pred[chosen_local] = 1
        out.append({"group": group, "n": len(loc),
                    "late_count": int(np.asarray(y)[loc].sum()),
                    "recall_top20_within_group": float(recall_score(np.asarray(y)[loc], pred, zero_division=0))})
    return pd.DataFrame(out)
