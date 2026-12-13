
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "database"))

from db import initialize_database, get_all_transactions

initialize_database()

st.set_page_config(
    page_title="Transaction History | FraudShield",
    page_icon="📜",
    layout="wide"
)

st.title("📜 Transaction History")
st.caption("Permanent transaction records stored in the FraudShield database.")
st.divider()

df = get_all_transactions()

if df.empty:
    st.info("No saved transactions found. Run Bulk Analysis first.")
    st.stop()

st.subheader("Database Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Saved Transactions", f"{len(df):,}")

col2.metric(
    "Fraud Predictions",
    int((df["ann_prediction"] == "Fraud").sum())
)

col3.metric(
    "High / Very High Risk",
    int(df["risk_category"].isin(["High", "Very High"]).sum())
)

st.divider()

st.subheader("Search and Filter")

c1, c2, c3 = st.columns(3)

with c1:
    transaction_type = st.selectbox(
        "Transaction Type",
        ["All"] + sorted(df["transaction_type"].dropna().unique().tolist())
    )

with c2:
    risk_category = st.selectbox(
        "Risk Category",
        ["All", "Low", "Medium", "High", "Very High"]
    )

with c3:
    prediction = st.selectbox(
        "ANN Prediction",
        ["All", "Fraud", "Legitimate"]
    )

filtered = df.copy()

if transaction_type != "All":
    filtered = filtered[
        filtered["transaction_type"] == transaction_type
    ]

if risk_category != "All":
    filtered = filtered[
        filtered["risk_category"] == risk_category
    ]

if prediction != "All":
    filtered = filtered[
        filtered["ann_prediction"] == prediction
    ]

st.divider()

st.subheader("Saved Transaction Records")

st.metric("Matching Records", len(filtered))

st.dataframe(
    filtered,
    use_container_width=True,
    height=450
)

st.divider()

st.subheader("Transaction Details")

if not filtered.empty:

    selected_id = st.selectbox(
        "Select Transaction ID",
        filtered["id"].tolist()
    )

    selected = filtered[
        filtered["id"] == selected_id
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Hybrid Risk Score",
        f"{selected['hybrid_risk_score']:.2f}/100"
    )

    b.metric(
        "Fraud Probability",
        f"{selected['fraud_probability']:.2f}%"
    )

    c.metric(
        "ANN Prediction",
        selected["ann_prediction"]
    )

    st.write("**Recommendation:**", selected["recommendation"])
    st.write("**Saved At:**", selected["created_at"])

else:
    st.warning("No records match your filters.")

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Export Database Records",
    data=csv,
    file_name="fraudshield_transaction_history.csv",
    mime="text/csv",
    use_container_width=True
)

st.caption("Records are retrieved directly from the local SQLite database.")
