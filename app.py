"""Read-only Streamlit view of the latest open-invoice scoring export."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "outputs" / "open_invoice_scores.csv"

st.set_page_config(page_title="Invoice collections risk", page_icon="📄", layout="wide")
st.title("Invoice collections risk")
st.caption("Review the highest-risk open invoices from the latest model run.")

if not SCORES.exists():
    st.info("No scored invoice export is available yet. Run `python src/run_analysis.py` from this project directory.")
    st.stop()

@st.cache_data(show_spinner=False)
def load_scores(path: str, modified: float) -> pd.DataFrame:
    del modified  # cache key invalidates when the export file changes
    data = pd.read_csv(path, parse_dates=["invoice_date", "due_date"])
    return data.sort_values("late_30_risk", ascending=False)

df = load_scores(str(SCORES), SCORES.stat().st_mtime)
if df.empty:
    st.warning("The latest run did not find any open positive invoices with a supported currency.")
    st.stop()

capacity = st.sidebar.slider("Collector capacity", min_value=5, max_value=50, value=20, step=5,
                             help="Share of filtered open invoices to include in the work queue.")
regions = ["All"] + sorted(df.region.dropna().astype(str).unique().tolist())
region = st.sidebar.selectbox("Region", regions)
view = df if region == "All" else df[df.region == region]
if view.empty:
    st.warning("No scored invoices match this filter.")
    st.stop()

queue_size = max(1, int(len(view) * capacity / 100))
queue = view.head(queue_size)
c1, c2, c3 = st.columns(3)
c1.metric("Open invoices", f"{len(view):,}")
c2.metric(f"Top {capacity}% work queue", f"{len(queue):,}")
c3.metric("Queue principal (USD)", f"${queue.amount_usd.sum():,.0f}")

left, right = st.columns([2, 1])
with left:
    st.subheader("Prioritized work queue")
    st.dataframe(queue[["invoice_id", "customer_id", "region", "industry", "invoice_type",
                        "credit_rating", "dispute_flag", "due_date", "amount_usd", "late_30_risk"]],
                 width="stretch", hide_index=True,
                 column_config={"late_30_risk": st.column_config.ProgressColumn(
                     "Late risk", min_value=0.0, max_value=1.0, format="%.1%%")})
    st.download_button("Download work queue", queue.to_csv(index=False).encode("utf-8"),
                       file_name="collections_work_queue.csv", mime="text/csv")
with right:
    st.subheader("Risk distribution")
    st.bar_chart(view.assign(risk_band=pd.cut(view.late_30_risk, bins=[0, .2, .4, .6, .8, 1.000001],
                                               include_lowest=True).astype(str))
                 .groupby("risk_band", observed=False).size().rename("invoice_count"))
    st.caption("Scores are calibrated probabilities from the latest completed run. They are ranking support, not a promise of payment outcome.")

st.caption(f"Score export: {SCORES.relative_to(ROOT)} · {len(df):,} open invoices · refresh by rerunning the analysis pipeline.")
