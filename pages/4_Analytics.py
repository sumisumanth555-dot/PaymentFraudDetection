
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Analytics | FraudShield",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FraudShield Analytics")
st.caption("Transaction intelligence and model performance overview.")
st.divider()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "saved_models"

# Model evaluation information
st.subheader("ANN Model Performance")

try:
    threshold = joblib.load(MODEL_DIR / "threshold.pkl")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test Accuracy", "99.92%")
    col2.metric("Precision", "83.33%")
    col3.metric("Recall", "44.30%")
    col4.metric("F1 Score", "57.85%")

    st.metric("Selected ANN Threshold", f"{threshold * 100:.2f}%")

    st.info(
        "The ANN achieved high precision but moderate recall on the "
        "held-out test set. Some fraudulent transactions may therefore "
        "remain undetected. These metrics describe the trained model, "
        "not the performance of every uploaded dataset."
    )

except Exception as error:
    st.warning(f"Model performance information unavailable: {error}")

st.divider()
st.subheader("Transaction Analytics")

if "bulk_results" not in st.session_state:

    st.info("Run Bulk Analysis to generate transaction analytics.")

else:

    df = st.session_state["bulk_results"].copy()

    valid = df[df["Risk Category"] != "Error"].copy()

    if valid.empty:
        st.warning("No successfully analysed transactions available.")

    else:

        total = len(valid)

        fraud = (
            valid["ANN Prediction"] == "Fraud"
        ).sum()

        legitimate = (
            valid["ANN Prediction"] == "Legitimate"
        ).sum()

        avg_risk = valid["Hybrid Risk Score"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Transactions", f"{total:,}")
        c2.metric("Fraud Predictions", f"{fraud:,}")
        c3.metric("Legitimate Predictions", f"{legitimate:,}")
        c4.metric("Average Risk Score", f"{avg_risk:.2f}/100")

        st.divider()

        # Risk distribution
        st.subheader("Risk Category Distribution")

        risk_data = (
            valid["Risk Category"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High", "Very High"],
                fill_value=0
            )
            .rename_axis("Category")
            .reset_index(name="Count")
        )

        fig1 = px.pie(
            risk_data,
            names="Category",
            values="Count",
            hole=0.5,
            title="Overall Risk Distribution"
        )

        st.plotly_chart(fig1, use_container_width=True)

        # ANN prediction distribution
        st.subheader("ANN Prediction Distribution")

        prediction_data = (
            valid["ANN Prediction"]
            .value_counts()
            .rename_axis("Prediction")
            .reset_index(name="Count")
        )

        fig2 = px.bar(
            prediction_data,
            x="Prediction",
            y="Count",
            color="Prediction",
            title="ANN Fraud vs Legitimate Predictions"
        )

        st.plotly_chart(fig2, use_container_width=True)

        # Risk score distribution
        st.subheader("Hybrid Risk Score Distribution")

        fig3 = px.histogram(
            valid,
            x="Hybrid Risk Score",
            nbins=20,
            title="Distribution of Hybrid Risk Scores"
        )

        st.plotly_chart(fig3, use_container_width=True)

        # Amount versus risk
        st.subheader("Transaction Amount vs Risk")

        fig4 = px.scatter(
            valid,
            x="amount",
            y="Hybrid Risk Score",
            color="Risk Category",
            hover_data=["type", "ANN Prediction"],
            title="Transaction Amount and Hybrid Risk"
        )

        st.plotly_chart(fig4, use_container_width=True)

st.divider()

st.caption(
    "ANN metrics are from the held-out test evaluation. "
    "Uploaded transaction analytics are descriptive results, "
    "not independent model validation."
)
