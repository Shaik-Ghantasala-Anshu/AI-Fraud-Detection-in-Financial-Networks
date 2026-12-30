
import pandas as pd
import json

print("Analyzing original PaySim dataset...")

file_path = "dataset/PS_20174392719_1491204439457_log.csv"

chunksize = 200000

total_transactions = 0
total_fraud = 0
total_normal = 0

type_statistics = {}

# NEW: Store statistics by time step
time_statistics = {}

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    # Overall transaction statistics
    total_transactions += len(chunk)

    total_fraud += int(chunk["isFraud"].sum())

    total_normal += int((chunk["isFraud"] == 0).sum())

    # Statistics by transaction type
    grouped = chunk.groupby("type").agg(
        transactions=("isFraud", "count"),
        fraud_transactions=("isFraud", "sum")
    )

    for transaction_type, row in grouped.iterrows():

        if transaction_type not in type_statistics:
            type_statistics[transaction_type] = {
                "transactions": 0,
                "fraud_transactions": 0
            }

        type_statistics[transaction_type]["transactions"] += int(
            row["transactions"]
        )

        type_statistics[transaction_type]["fraud_transactions"] += int(
            row["fraud_transactions"]
        )

    # NEW: Statistics by PaySim time step
    step_grouped = chunk.groupby("step").agg(
        transactions=("isFraud", "count"),
        fraud_transactions=("isFraud", "sum")
    )

    for step, row in step_grouped.iterrows():

        step = int(step)

        if step not in time_statistics:
            time_statistics[step] = {
                "transactions": 0,
                "fraud_transactions": 0,
                "normal_transactions": 0
            }

        transactions = int(row["transactions"])
        fraud_transactions = int(row["fraud_transactions"])
        normal_transactions = transactions - fraud_transactions

        time_statistics[step]["transactions"] += transactions

        time_statistics[step]["fraud_transactions"] += fraud_transactions

        time_statistics[step]["normal_transactions"] += normal_transactions


# Sort time steps and convert to list
time_statistics_list = []

for step in sorted(time_statistics.keys()):

    time_statistics_list.append({
        "step": step,
        "transactions": time_statistics[step]["transactions"],
        "fraud_transactions": time_statistics[step]["fraud_transactions"],
        "normal_transactions": time_statistics[step]["normal_transactions"]
    })


# Create final analytics summary
summary = {
    "total_transactions": total_transactions,
    "total_fraud": total_fraud,
    "total_normal": total_normal,

    "fraud_percentage": round(
        (total_fraud / total_transactions) * 100, 4
    ),

    "type_statistics": type_statistics,

    # NEW: Fraud trends over time
    "time_statistics": time_statistics_list
}


# Save analytics summary
with open("dataset/analytics_summary.json", "w") as file:
    json.dump(summary, file, indent=4)


# Display results
print("\nANALYTICS COMPLETED")

print("Total Transactions:", total_transactions)
print("Fraud Transactions:", total_fraud)
print("Normal Transactions:", total_normal)

print("Fraud Percentage:", summary["fraud_percentage"], "%")

print("\nTime Steps Analyzed:", len(time_statistics_list))

print("\nFirst 5 Time Step Statistics:")

for item in time_statistics_list[:5]:
    print(item)

print("\nSaved to dataset/analytics_summary.json")
