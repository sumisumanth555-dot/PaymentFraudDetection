
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "database"))

from db import initialize_database, get_all_transactions

initialize_database()

st.set_page_config(
    page_title="Fraud Monitoring | FraudShield",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Fraud Monitoring")
st.caption("Monitor suspicious transactions stored in the database.")
st.divider()

df = get_all_transactions()

if df.empty:
    st.info("No saved transactions available. Run Bulk Analysis first.")
    st.stop()

st.subheader("Monitoring Overview")

total = len(df)
fraud = (df["ann_prediction"] == "Fraud").sum()
high_risk = df["risk_category"].isin(["High", "Very High"]).sum()
very_high = (df["risk_category"] == "Very High").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", f"{total:,}")
c2.metric("ANN Fraud Predictions", int(fraud))
c3.metric("High / Very High Risk", int(high_risk))
c4.metric("Very High Risk", int(very_high))

st.divider()

st.subheader("Filter Transactions")

col1, col2 = st.columns(2)

with col1:
    categories = st.multiselect(
        "Risk Categories",
        ["Low", "Medium", "High", "Very High"],
        default=["High", "Very High"]
    )

with col2:
    predictions = st.multiselect(
        "ANN Predictions",
        ["Fraud", "Legitimate"],
        default=["Fraud", "Legitimate"]
    )

filtered = df[
    df["risk_category"].isin(categories) &
    df["ann_prediction"].isin(predictions)
].copy()

st.divider()

st.subheader("Risk Distribution")

risk_data = (
    df["risk_category"]
    .value_counts()
    .reindex(
        ["Low", "Medium", "High", "Very High"],
        fill_value=0
    )
    .rename_axis("Risk Category")
    .reset_index(name="Transactions")
)

fig = px.bar(
    risk_data,
    x="Risk Category",
    y="Transactions",
    color="Risk Category",
    title="Saved Transactions by Risk Category"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("🚨 Transactions Requiring Attention")

attention = filtered[
    filtered["risk_category"].isin(["High", "Very High"]) |
    (filtered["ann_prediction"] == "Fraud")
].copy()

attention = attention.sort_values(
    "hybrid_risk_score",
    ascending=False
)

if attention.empty:
    st.success("No transactions currently require attention.")
else:
    st.dataframe(
        attention,
        use_container_width=True
    )

st.divider()

st.subheader("All Monitored Transactions")

st.dataframe(
    filtered,
    use_container_width=True
)

csv = attention.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Attention Report",
    data=csv,
    file_name="fraudshield_attention_report.csv",
    mime="text/csv"
)

st.caption(
    "Flagged transactions require manual verification. "
    "A model prediction does not establish that a transaction is fraudulent."
)
