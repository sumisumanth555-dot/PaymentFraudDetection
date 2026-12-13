
import sys
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "models"))

from fuzzy_model import assess_risk

# Load trained ANN components
MODEL_DIR = PROJECT_ROOT / "saved_models"

ann_model = joblib.load(MODEL_DIR / "ann_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
threshold = joblib.load(MODEL_DIR / "threshold.pkl")

def calculate_amount_risk(amount):
    """
    Calculate transaction amount risk.
    Uses a logarithmic scale to handle large amounts.
    """

    amount = max(float(amount), 0)

    score = (np.log1p(amount) / np.log1p(1000000)) * 100

    return round(float(np.clip(score, 0, 100)), 2)

def calculate_behavior_risk(
    transaction_frequency,
    balance_mismatch
):
    """
    Calculate behavioural risk from transaction frequency
    and sender balance mismatch.
    """

    frequency_score = min(
        max(float(transaction_frequency), 0) / 20 * 100,
        100
    )

    mismatch_score = 100 if balance_mismatch else 0

    behavior_score = (
        0.65 * frequency_score
        + 0.35 * mismatch_score
    )

    return round(float(behavior_score), 2)

def predict_transaction(
    transaction,
    transaction_frequency=1
):
    """
    Hybrid ANN + Fuzzy Logic fraud prediction.

    transaction must contain:
    step, type, amount, oldbalanceOrg, newbalanceOrig,
    oldbalanceDest, newbalanceDest
    """

    required_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    for column in required_columns:
        if column not in transaction:
            raise ValueError(
                f"Missing transaction field: {column}"
            )

    if transaction["type"] not in [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]:
        raise ValueError("Invalid transaction type.")

    numeric_fields = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    values = {}

    for field in numeric_fields:
        values[field] = float(transaction[field])

        if not np.isfinite(values[field]) or values[field] < 0:
            raise ValueError(
                f"{field} must be a valid non-negative number."
            )

    if not np.isfinite(float(transaction_frequency)):
        raise ValueError("Invalid transaction frequency.")

    if float(transaction_frequency) < 0:
        raise ValueError("Transaction frequency cannot be negative.")

    # Create ANN input
    row = {
        "step": values["step"],
        "amount": values["amount"],
        "oldbalanceOrg": values["oldbalanceOrg"],
        "newbalanceOrig": values["newbalanceOrig"],
        "oldbalanceDest": values["oldbalanceDest"],
        "newbalanceDest": values["newbalanceDest"],

        "log_amount": np.log1p(values["amount"]),

        "origin_balance_change": (
            values["oldbalanceOrg"]
            - values["newbalanceOrig"]
        ),

        "destination_balance_change": (
            values["newbalanceDest"]
            - values["oldbalanceDest"]
        ),

        "origin_balance_error": (
            values["oldbalanceOrg"]
            - values["amount"]
            - values["newbalanceOrig"]
        ),

        "destination_balance_error": (
            values["oldbalanceDest"]
            + values["amount"]
            - values["newbalanceDest"]
        ),

        "origin_zero_balance": int(
            values["oldbalanceOrg"] == 0
        ),

        "destination_zero_balance": int(
            values["oldbalanceDest"] == 0
        )
    }

    for transaction_type in [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]:
        row[f"type_{transaction_type}"] = int(
            transaction["type"] == transaction_type
        )

    input_df = pd.DataFrame(
        [row],
        columns=feature_names
    )

    # ANN prediction
    scaled_input = scaler.transform(input_df)

    fraud_probability = float(
        ann_model.predict_proba(scaled_input)[0][1]
    ) * 100

    ann_prediction = (
        "Fraud"
        if fraud_probability >= threshold * 100
        else "Legitimate"
    )

    # Balance mismatch
    balance_mismatch = (
        abs(
            values["oldbalanceOrg"]
            - values["amount"]
            - values["newbalanceOrig"]
        ) > 0.01
    )

    # Additional risk factors
    amount_risk = calculate_amount_risk(
        values["amount"]
    )

    behavior_risk = calculate_behavior_risk(
        transaction_frequency,
        balance_mismatch
    )

    # Fuzzy Logic assessment
    fuzzy_result = assess_risk(
        fraud_probability,
        amount_risk,
        behavior_risk
    )

    # Hybrid recommendation
    risk_score = fuzzy_result["risk_score"]

    if risk_score >= 85:
        recommendation = "Flag for urgent manual review"
    elif risk_score >= 70:
        recommendation = "Require additional verification"
    elif risk_score >= 40:
        recommendation = "Monitor transaction"
    else:
        recommendation = "Low risk - continue normal monitoring"

    return {
        "ann_prediction": ann_prediction,
        "fraud_probability": round(fraud_probability, 2),
        "ann_threshold": round(threshold * 100, 2),

        "amount_risk": amount_risk,
        "behavior_risk": behavior_risk,

        "fuzzy_risk_score": fuzzy_result["risk_score"],
        "risk_category": fuzzy_result["risk_category"],

        "recommendation": recommendation
    }

if __name__ == "__main__":

    sample_transaction = {
        "step": 100,
        "type": "TRANSFER",
        "amount": 45000,
        "oldbalanceOrg": 50000,
        "newbalanceOrig": 5000,
        "oldbalanceDest": 10000,
        "newbalanceDest": 55000
    }

    result = predict_transaction(
        sample_transaction,
        transaction_frequency=8
    )

    print("\n" + "=" * 50)
    print(" FRAUDSHIELD - HYBRID PREDICTION")
    print("=" * 50)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nHYBRID PREDICTION COMPLETED!")