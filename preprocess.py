import pandas as pd
import os

DATASET_PATH = os.path.join(
    "dataset",
    "PS_20174392719_1491204439457_log.csv"
)

OUTPUT_PATH = os.path.join(
    "dataset",
    "processed_sample.csv"
)

print("Preparing processed sample dataset...")

df = pd.read_csv(DATASET_PATH, nrows=100000)

# Create sender balance error feature
df["errorBalanceOrg"] = (
    df["oldbalanceOrg"]
    - df["amount"]
    - df["newbalanceOrig"]
)

# Encode transaction type
encoded_df = pd.get_dummies(
    df["type"],
    prefix="type",
    dtype=int
)

# Select numerical features
features = df[
    [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "errorBalanceOrg"
    ]
]

# Combine features
processed_df = pd.concat(
    [features, encoded_df],
    axis=1
)

# Add fraud target
processed_df["isFraud"] = df["isFraud"]

# Save processed dataset
processed_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nPROCESSED DATASET CREATED")
print("Rows:", len(processed_df))
print("Columns:", len(processed_df.columns))
print("Saved to:", OUTPUT_PATH)

print("\nFIRST 5 ROWS:")
print(processed_df.head())

print("\nFRAUD DISTRIBUTION:")
print(processed_df["isFraud"].value_counts())