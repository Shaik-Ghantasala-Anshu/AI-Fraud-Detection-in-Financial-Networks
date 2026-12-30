
import pandas as pd
import os

DATASET_PATH = os.path.join(
    "dataset",
    "PS_20174392719_1491204439457_log.csv"
)

OUTPUT_PATH = os.path.join(
    "dataset",
    "training_sample.csv"
)

print("Loading fraud transactions...")

fraud_df = pd.read_csv(DATASET_PATH)

fraud_df = fraud_df[fraud_df["isFraud"] == 1]

print("Total fraud transactions:", len(fraud_df))

print("\nSampling normal transactions...")

normal_df = pd.read_csv(DATASET_PATH)

normal_df = normal_df[normal_df["isFraud"] == 0]

normal_sample = normal_df.sample(
    n=200000,
    random_state=42
)

print("Normal transactions sampled:", len(normal_sample))

print("\nCombining datasets...")

sample_df = pd.concat(
    [fraud_df, normal_sample],
    ignore_index=True
)

sample_df = sample_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

sample_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nTRAINING DATASET CREATED")
print("Total rows:", len(sample_df))
print("Fraud transactions:", (sample_df["isFraud"] == 1).sum())
print("Normal transactions:", (sample_df["isFraud"] == 0).sum())

print("\nSaved to:", OUTPUT_PATH)
