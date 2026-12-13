
import pandas as pd
import os

file_path = "dataset/paysim.csv"

if not os.path.exists(file_path):
    print("Dataset not found!")
else:
    df = pd.read_csv(file_path, nrows=10)

    print("\nDATASET LOADED SUCCESSFULLY")
    print("\nFirst 10 records:")
    print(df.head())

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDataset shape (first 10 rows loaded):")
    print(df.shape)