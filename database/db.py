
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "fraudshield.db"

def get_connection():
    return sqlite3.connect(DATABASE_PATH)

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            step INTEGER,
            transaction_type TEXT,
            amount REAL,
            oldbalance_org REAL,
            newbalance_orig REAL,
            oldbalance_dest REAL,
            newbalance_dest REAL,
            ann_prediction TEXT,
            fraud_probability REAL,
            amount_risk REAL,
            behavior_risk REAL,
            hybrid_risk_score REAL,
            risk_category TEXT,
            recommendation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()

def save_transactions(df):

    if df.empty:
        return 0

    connection = get_connection()
    cursor = connection.cursor()

    saved_count = 0

    for _, row in df.iterrows():

        try:
            cursor.execute("""
                INSERT INTO transactions (
                    step,
                    transaction_type,
                    amount,
                    oldbalance_org,
                    newbalance_orig,
                    oldbalance_dest,
                    newbalance_dest,
                    ann_prediction,
                    fraud_probability,
                    amount_risk,
                    behavior_risk,
                    hybrid_risk_score,
                    risk_category,
                    recommendation
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                int(row["step"]),
                str(row["type"]),
                float(row["amount"]),
                float(row["oldbalanceOrg"]),
                float(row["newbalanceOrig"]),
                float(row["oldbalanceDest"]),
                float(row["newbalanceDest"]),
                str(row["ANN Prediction"]),
                float(row["Fraud Probability (%)"]),
                float(row["Amount Risk"]),
                float(row["Behaviour Risk"]),
                float(row["Hybrid Risk Score"]),
                str(row["Risk Category"]),
                str(row["Recommendation"])
            ))

            saved_count += 1

        except (ValueError, TypeError, KeyError):
            continue

    connection.commit()
    connection.close()

    return saved_count

def get_all_transactions():

    connection = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM transactions ORDER BY created_at DESC, id DESC",
        connection
    )

    connection.close()

    return df

def get_transaction_count():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM transactions")

    count = cursor.fetchone()[0]

    connection.close()

    return count