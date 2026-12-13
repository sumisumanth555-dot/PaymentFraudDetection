
import pandas as pd
import numpy as np

def load_and_preprocess(
    file_path="dataset/paysim.csv",
    sample_fraction=0.05,
    chunksize=100000
):
    print("Loading PaySim dataset...")

    sampled_chunks = []

    # Read the large dataset in manageable chunks
    for chunk in pd.read_csv(
        file_path,
        chunksize=chunksize,
        low_memory=False
    ):
        sampled = chunk.sample(
            frac=sample_fraction,
            random_state=42
        )
        sampled_chunks.append(sampled)

    df = pd.concat(sampled_chunks, ignore_index=True)

    print("Sample loaded:", len(df), "transactions")

    # Remove duplicate and missing records
    df = df.drop_duplicates()
    df = df.dropna()

    # Remove unnecessary columns
    df = df.drop(
        columns=["nameOrig", "nameDest", "isFlaggedFraud"],
        errors="ignore"
    )

    # Create additional transaction features
    df["log_amount"] = np.log1p(df["amount"])

    df["origin_balance_change"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    df["destination_balance_change"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    df["origin_balance_error"] = (
        df["oldbalanceOrg"]
        - df["amount"]
        - df["newbalanceOrig"]
    )

    df["destination_balance_error"] = (
        df["oldbalanceDest"]
        + df["amount"]
        - df["newbalanceDest"]
    )

    df["origin_zero_balance"] = (
        df["oldbalanceOrg"] == 0
    ).astype(int)

    df["destination_zero_balance"] = (
        df["oldbalanceDest"] == 0
    ).astype(int)

    # Convert transaction type into numerical columns
    df = pd.get_dummies(
        df,
        columns=["type"],
        dtype=int
    )

    # Handle infinite and invalid values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Separate input features and target
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"].astype(int)

    print("\nPREPROCESSING COMPLETED")
    print("-----------------------------")
    print("Total records:", len(df))
    print("Total features:", X.shape[1])
    print("\nFraud distribution:")
    print(y.value_counts())
    print("\nFraud percentages:")
    print(y.value_counts(normalize=True) * 100)

    return X, y