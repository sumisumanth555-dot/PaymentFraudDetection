
import streamlit as st
import sys
import pandas as pd
import plotly.express as px
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "modules"))

sys.path.insert(0, str(PROJECT_ROOT / "database"))

from db import initialize_database, save_transactions

initialize_database()

from hybrid_prediction import predict_transaction

st.set_page_config(
    page_title="Bulk Analysis | FraudShield",
    page_icon="📁",
    layout="wide"
)

st.title("📁 Bulk Transaction Analysis")
st.caption("Analyse multiple digital payment transactions using ANN + Fuzzy Logic.")
st.divider()

st.subheader("Upload Transaction Dataset")

st.info(
    "Upload a CSV containing the transaction fields shown below. "
    "Each row will be analysed independently."
)

required_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

with st.expander("View required CSV columns"):
    st.code(", ".join(required_columns))

uploaded_file = st.file_uploader(
    "Choose transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")

        elif df.empty:
            st.warning("The uploaded CSV is empty.")

        else:
            st.success(f"Loaded {len(df):,} transactions.")

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            if st.button(
                "🚀 Analyse All Transactions",
                use_container_width=True
            ):

                results = []
                progress = st.progress(0)
                status = st.empty()

                for index, row in df.iterrows():

                    transaction = {
                        "step": row["step"],
                        "type": row["type"],
                        "amount": row["amount"],
                        "oldbalanceOrg": row["oldbalanceOrg"],
                        "newbalanceOrig": row["newbalanceOrig"],
                        "oldbalanceDest": row["oldbalanceDest"],
                        "newbalanceDest": row["newbalanceDest"]
                    }

                    try:
                        prediction = predict_transaction(
                            transaction,
                            transaction_frequency=1
                        )

                        results.append({
                            "ANN Prediction": prediction["ann_prediction"],
                            "Fraud Probability (%)": prediction["fraud_probability"],
                            "Amount Risk": prediction["amount_risk"],
                            "Behaviour Risk": prediction["behavior_risk"],
                            "Hybrid Risk Score": prediction["fuzzy_risk_score"],
                            "Risk Category": prediction["risk_category"],
                            "Recommendation": prediction["recommendation"]
                        })

                    except Exception as error:
                        results.append({
                            "ANN Prediction": "Error",
                            "Fraud Probability (%)": None,
                            "Amount Risk": None,
                            "Behaviour Risk": None,
                            "Hybrid Risk Score": None,
                            "Risk Category": "Error",
                            "Recommendation": str(error)
                        })

                    progress.progress((index + 1) / len(df))
                    status.text(
                        f"Analysing {index + 1:,} / {len(df):,}"
                    )

                result_df = pd.concat(
                    [df.reset_index(drop=True),
                     pd.DataFrame(results)],
                    axis=1
                )

                st.session_state["bulk_results"] = result_df

                # Save successful transactions permanently
                valid_results = result_df[
                    result_df["Risk Category"] != "Error"
                ]

                saved_count = save_transactions(valid_results)

                status.success("Bulk analysis completed!")

                st.success(
                    f"{saved_count} transactions saved permanently to FraudShield database."
                )

    except Exception as error:
        st.error(f"Unable to read CSV: {error}")

if "bulk_results" in st.session_state:

    result_df = st.session_state["bulk_results"]

    st.divider()
    st.subheader("📊 Analysis Results")

    total = len(result_df)

    fraud_count = (
        result_df["ANN Prediction"] == "Fraud"
    ).sum()

    low = (result_df["Risk Category"] == "Low").sum()
    medium = (result_df["Risk Category"] == "Medium").sum()
    high = (result_df["Risk Category"] == "High").sum()
    very_high = (result_df["Risk Category"] == "Very High").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("ANN Fraud Predictions", f"{fraud_count:,}")
    col3.metric("High Risk", f"{high + very_high:,}")
    col4.metric("Analysis Errors", int((result_df["Risk Category"] == "Error").sum()))

    st.subheader("Risk Distribution")

    chart_data = pd.DataFrame({
        "Risk Category": ["Low", "Medium", "High", "Very High"],
        "Transactions": [low, medium, high, very_high]
    })

    fig = px.pie(
        chart_data,
        names="Risk Category",
        values="Transactions",
        hole=0.55,
        title="Transaction Risk Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Transaction Results")
    st.dataframe(result_df, use_container_width=True)

    csv = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Analysis Results",
        data=csv,
        file_name="fraudshield_bulk_analysis.csv",
        mime="text/csv",
        use_container_width=True
    )