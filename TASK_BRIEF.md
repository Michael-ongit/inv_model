# Intern Task: Predicting Late Invoice Payments (Order-to-Cash)

## Business context
A finance operations team chases overdue invoices manually. Collectors can only contact ~20% of open invoices per week. Goal: **rank open invoices by the probability they will be paid more than 30 days after the due date**, so collectors work the riskiest ones first.

## Input data (provided, synthetic)
| File | Rows | Description |
|---|---|---|
| `invoices.csv` | ~24,000 | One row per invoice: dates, amount, currency, type, dispute flag, payment date |
| `customers.csv` | 600 | Customer master: industry, region, credit rating, payment terms |

Data is intentionally messy, as in real ERP extracts. Part of the task is finding and handling the issues (documented in your own data-quality log). Snapshot date: **2026-10-31**. Invoices with no `payment_date` are still open at the snapshot.

`generate_data.py` recreates the data (seed fixed) and is for the reviewer only. Do not use it for modeling.

## Tasks

**Task 1: Data audit and target definition (Day 1-2)**
- Profile both tables. Document every quality issue found, how you handled it, and the impact (e.g. duplicates, credit notes, currency inconsistencies, missing values).
- Define the target: `late_30 = 1` if paid more than 30 days after `due_date`. Decide how to treat open invoices and justify it (hint: censoring).
- Identify any column that would leak the target and exclude it. State why.

**Task 2: Features and time-based validation (Day 3-4)**
- Build features available **at invoice creation time only**: amount (normalized across currencies, assumption stated), terms, type, dispute flag, customer attributes, month-end effect.
- Add customer history features (e.g. past late rate, average days late) computed using **only invoices paid before the current invoice date**.
- Split by time (train on earlier invoices, test on the most recent 3 months). Explain why a random split overstates performance.

**Task 3: Modeling and business evaluation (Day 5-7)**
- Baseline: rule-based (e.g. "credit rating C/D or disputed = high risk"). Then Logistic Regression and a gradient boosting model (LightGBM/XGBoost) in a leakage-safe sklearn `Pipeline`.
- Report PR-AUC, ROC-AUC, and **precision/recall at top 20%** (the collectors' capacity). Do not report accuracy alone.
- Calibrate probabilities and show a calibration plot.
- Quantify business value: if collectors work the top 20% by model score vs. the rule baseline, how much overdue **amount** is captured?

**Task 4: Explainability and fairness check (Day 8)**
- Top drivers via SHAP (global) and explain 3 individual invoice predictions.
- Check performance across `region` and `industry`; flag any group with notably worse recall.

**Task 5: Handover (Day 9-10)**
- One-page summary for the collections manager (in plain language, with a recommended weekly workflow).
- Short model card: purpose, data, metrics, limitations, retraining suggestion.

## Deliverables
- Git repo: `src/` modules (not only a notebook), `notebooks/` for EDA, `requirements.txt`, `README.md` with how to run
- Data-quality log, model card, 1-page summary
- At least 3 unit tests (e.g. no future information in history features, target definition, deduplication)

## Evaluation rubric
| Area | What a reviewer looks for |
|---|---|
| Data handling | All planted issues found; decisions justified |
| Leakage awareness | Leak column excluded; history features are point-in-time |
| Validation | Time-based split; metric tied to collector capacity |
| Business thinking | Amount-weighted value, not just model metrics |
| Code quality | Modular, reproducible, tested |
| Communication | Clear to a non-technical reader |

## Stretch goals
Survival model for days-to-pay; weekly retraining trigger using drift detection; simple Streamlit scoring page.
