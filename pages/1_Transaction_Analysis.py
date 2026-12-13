
import streamlit as st
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "modules"))

sys.path.insert(0, str(PROJECT_ROOT / "database"))

from db import initialize_database, save_transactions

initialize_database()

from hybrid_prediction import predict_transaction

st.set_page_config(
    page_title="Transaction Analysis | FraudShield",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Transaction Analysis")
st.caption("Hybrid ANN + Fuzzy Logic Fraud Detection")

st.divider()

st.markdown("### Transaction Details")

with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    with col1:
        transaction_type = st.selectbox(
            "Transaction Type",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"]
        )

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=45000.0,
            step=1000.0
        )

        step = st.number_input(
            "Transaction Time Step",
            min_value=0,
            value=100
        )

        oldbalance_org = st.number_input(
            "Sender Previous Balance",
            min_value=0.0,
            value=50000.0
        )

    with col2:
        newbalance_orig = st.number_input(
            "Sender New Balance",
            min_value=0.0,
            value=5000.0
        )

        oldbalance_dest = st.number_input(
            "Receiver Previous Balance",
            min_value=0.0,
            value=10000.0
        )

        newbalance_dest = st.number_input(
            "Receiver New Balance",
            min_value=0.0,
            value=55000.0
        )

        frequency = st.number_input(
            "Recent Transaction Frequency",
            min_value=0,
            max_value=100,
            value=8
        )

    submitted = st.form_submit_button(
        "🔍 Analyse Transaction",
        use_container_width=True
    )

if submitted:

    transaction = {
        "step": step,
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalance_org,
        "newbalanceOrig": newbalance_orig,
        "oldbalanceDest": oldbalance_dest,
        "newbalanceDest": newbalance_dest
    }

    try:
        result = predict_transaction(
            transaction,
            transaction_frequency=frequency
        )
        # Save individual transaction to database
        transaction_record = pd.DataFrame([{
        **transaction,
        "ANN Prediction": result["ann_prediction"],
        "Fraud Probability (%)": result["fraud_probability"],
        "Amount Risk": result["amount_risk"],
        "Behaviour Risk": result["behavior_risk"],
        "Hybrid Risk Score": result["fuzzy_risk_score"],
        "Risk Category": result["risk_category"],
        "Recommendation": result["recommendation"]
        }])

        saved_count = save_transactions(transaction_record)

        if saved_count:
            st.success("Transaction saved permanently to database.")
        else:
            st.error("Transaction could not be saved.")

        st.divider()
        st.markdown("## Analysis Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "ANN Fraud Probability",
            f"{result['fraud_probability']:.2f}%"
        )

        c2.metric(
            "Hybrid Risk Score",
            f"{result['fuzzy_risk_score']:.2f}/100"
        )

        c3.metric(
            "ANN Decision",
            result["ann_prediction"]
        )

        score = result["fuzzy_risk_score"]

        st.markdown("### Overall Risk Assessment")

        st.progress(score / 100)

        category = result["risk_category"]

        if category == "Low":
            st.success(f"LOW RISK — {score}/100")

        elif category == "Medium":
            st.warning(f"MEDIUM RISK — {score}/100")

        else:
            st.error(f"{category.upper()} RISK — {score}/100")

        st.markdown("### Risk Factor Breakdown")

        a, b = st.columns(2)

        a.metric("Amount Risk", result["amount_risk"])
        b.metric("Behaviour Risk", result["behavior_risk"])

        st.markdown("### Recommended Action")
        st.info(result["recommendation"])

        st.caption(
            "This is an academic fraud-risk screening prototype. "
            "High-risk results require verification and manual review."
        )

    except Exception as error:
        st.error(f"Analysis failed: {error}")