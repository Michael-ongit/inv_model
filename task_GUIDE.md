# Intern Guide: Predicting Late Invoice Payments (5-Day Plan)

## 1. The story in plain words
Our company sends invoices to customers. Each invoice has a **due date**. Some customers pay on time, some pay very late. Collectors call customers to chase payment, but they can only call about **1 in 5 open invoices** each week.

**Your job:** build a model that gives each invoice a "risk of paying late" score, so collectors call the riskiest ones first.

"Late" here means: **paid more than 30 days after the due date.**

## 2. What you get
| File | What it is |
|---|---|
| `invoices.csv` | One row per invoice (amount, dates, type, disputed or not, payment date) |
| `customers.csv` | One row per customer (industry, region, credit rating, payment terms) |

Join them on `customer_id`. The data is messy on purpose, like real company data. Finding the mess is part of the job.

## 3. Key ideas (read first, 30 minutes)
- **Target:** what we predict. Here `late_30` (1 = paid more than 30 days late, else 0).
- **Leakage:** using information not known at prediction time. `days_past_due_at_payment` is only known after payment, so it gives away the answer. Never use it as a feature.
- **Open invoice:** no `payment_date` yet, so the outcome is unknown. Exclude from training.
- **Time-based split:** train on the past, test on the most recent period. A random split lets the model "see the future" and looks falsely good.
- **Top 20% metric:** collectors can call only 20%, so we measure how many truly late invoices fall in the model's top 20% list.

## 4. Five-day plan

### Day 1: Understand and clean the data
1. Load both files. Check shape, data types, missing values, duplicate `invoice_id`s.
2. Look for odd values: negative amounts, currency spellings, region casing.
3. Fix issues and record each in a **data quality log** (Issue / Rows affected / What I did / Why).
4. Define the target `late_30` and drop open invoices. Write one sentence on why.
5. List which columns are leaks and why.

Output: notebook with cleaning code, quality log (aim for 5+ issues), clean table with `late_30`.

### Day 2: Features and time split
Use only information known **when the invoice is created**:
- Invoice: amount (convert currencies with simple fixed rates, state your assumption), type, dispute flag, payment terms, month-end flag.
- Customer: industry, region, credit rating, years as customer.
- **Customer history:** each customer's late rate from invoices **paid before this invoice's date**. This is the trickiest part. Using later invoices is leakage.

Then split by time: train on everything before the last 3 months, test on the last 3 months. Write 3 lines on why a random split would be wrong.

Output: feature table, time split, one unit test proving the history feature does not use future data.

### Day 3: Models
Train and compare three approaches on the test set:
1. **Rule baseline:** "high risk if credit rating is C or D, or invoice is disputed."
2. **Logistic Regression.**
3. **Gradient boosting** (LightGBM or XGBoost).

Use a scikit-learn `Pipeline` so imputing and encoding are learned only from training data. For imbalance, try `class_weight='balanced'`.

Output: three trained models and a comparison table.

### Day 4: Evaluate and explain
- Report ROC-AUC, PR-AUC, and **precision and recall in the top 20%** of scores. Do not report accuracy alone (a model saying "nobody is late" would get about 71% accuracy and be useless).
- **Money view:** overdue amount captured in the top 20%, model vs. rule baseline.
- SHAP summary plot: top 5 drivers, one sentence each.
- Explain 2 individual invoices (why one is high risk, one low).

Output: results table, plots, and a short written takeaway.

### Day 5: Package and present
1. **One-page summary** for the collections manager in plain language: what the model does, how much better it is than the current rule, how to use it weekly.
2. **Mini model card** (5 lines): purpose, data, metrics, main limitation, when to retrain.
3. **Repo cleanup:** `README.md` (how to run), `requirements.txt`, code in `src/` or a clean notebook, pushed to Git.
4. 10-minute walkthrough to your mentor.

## 5. Daily checkpoints
| End of | Show your mentor |
|---|---|
| Day 1 | Quality log and target definition |
| Day 2 | Features, time split, leakage test passing |
| Day 3 | Model comparison table |
| Day 4 | Metrics, money view and SHAP |
| Day 5 | Repo, one-pager, walkthrough |

## 6. Common mistakes to avoid
- Using `days_past_due_at_payment` or `payment_date` as a feature.
- Treating open invoices as "not late".
- Random train/test split.
- Computing customer history from the full dataset instead of past invoices only.
- Reporting only accuracy.
- Not stating assumptions (currency rates, duplicate handling).

## 7. Assessment
Data handling, leakage awareness, correct validation, business thinking (money captured), reproducible code, and clear communication. Good reasoning matters more than the highest score.

## 8. Optional extras (only if time remains)
Probability calibration plot, performance check by region and industry, hyperparameter tuning, more unit tests.

## 9. Tools
Python, pandas, scikit-learn, LightGBM or XGBoost, SHAP, matplotlib/seaborn, pytest, Git.
