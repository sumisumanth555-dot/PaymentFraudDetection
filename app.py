
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT / "database"))

from db import initialize_database, get_all_transactions

initialize_database()

st.set_page_config(
    page_title="FraudShield | Payment Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background: #080D18;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.metric-card {
    background: #111827;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetric"] {
    background: #111827;
    padding: 18px;
    border: 1px solid #263449;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #F1F5F9;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("# 🛡️ FraudShield")
    st.caption("Payment Intelligence System")
    st.divider()

    st.page_link("app.py", label="Dashboard", icon="🏠")
    st.page_link(
        "pages/1_Transaction_Analysis.py",
        label="Transaction Analysis",
        icon="🔍"
    )
    st.page_link(
        "pages/2_Bulk_Analysis.py",
        label="Bulk Analysis",
        icon="📁"
    )
    st.page_link(
        "pages/3_Fraud_Monitoring.py",
        label="Fraud Monitoring",
        icon="🚨"
    )
    st.page_link(
        "pages/4_Analytics.py",
        label="Analytics",
        icon="📊"
    )
    st.page_link(
        "pages/5_Transaction_History.py",
        label="Transaction History",
        icon="📜"
    )

    st.divider()
    st.caption("Hybrid ANN + Fuzzy Logic")
    st.caption("Academic Research Prototype")

# Dashboard heading
st.title("🛡️ FraudShield Dashboard")
st.caption("Intelligent Digital Payment Fraud Risk Detection")
st.divider()

# Fetch database records
df = get_all_transactions()

if df.empty:

    st.info(
        "No transaction data available yet. "
        "Analyse transactions to populate your dashboard."
    )

    total = fraud = legitimate = high_risk = 0
    average_risk = 0

else:

    total = len(df)

    fraud = int(
        (df["ann_prediction"] == "Fraud").sum()
    )

    legitimate = int(
        (df["ann_prediction"] == "Legitimate").sum()
    )

    high_risk = int(
        df["risk_category"].isin(
            ["High", "Very High"]
        ).sum()
    )

    average_risk = float(
        df["hybrid_risk_score"].mean()
    )

# KPI section
st.subheader("System Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", f"{total:,}")
c2.metric("Fraud Predictions", f"{fraud:,}")
c3.metric("Legitimate Predictions", f"{legitimate:,}")
c4.metric("High Risk Transactions", f"{high_risk:,}")

st.metric(
    "Average Hybrid Risk Score",
    f"{average_risk:.2f}/100"
)

st.divider()

if not df.empty:

    # Risk distribution
    left, right = st.columns(2)

    with left:
        st.subheader("Risk Distribution")

        risk_data = (
            df["risk_category"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High", "Very High"],
                fill_value=0
            )
            .rename_axis("Risk")
            .reset_index(name="Transactions")
        )

        fig1 = px.pie(
            risk_data,
            names="Risk",
            values="Transactions",
            hole=0.55
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with right:
        st.subheader("ANN Predictions")

        prediction_data = (
            df["ann_prediction"]
            .value_counts()
            .rename_axis("Prediction")
            .reset_index(name="Transactions")
        )

        fig2 = px.bar(
            prediction_data,
            x="Prediction",
            y="Transactions",
            color="Prediction"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.divider()

    # Recent transactions
    st.subheader("Recent Transactions")

    recent = df.head(10)

    st.dataframe(
        recent[
            [
                "id",
                "transaction_type",
                "amount",
                "ann_prediction",
                "hybrid_risk_score",
                "risk_category",
                "created_at"
            ]
        ],
        use_container_width=True
    )

else:

    st.subheader("System Status")

    st.info(
        "The system is ready. Upload a transaction dataset "
        "or analyse an individual transaction to get started."
    )

st.divider()

st.caption(
    "FraudShield | Intelligent Digital Payment Fraud Risk Detection | "
    "ANN + Fuzzy Logic | Academic Prototype"
)
