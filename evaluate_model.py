
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("Loading dataset and trained model...")

df = pd.read_csv("dataset/training_sample.csv")
model = joblib.load("models/fraud_detection_model.pkl")

# Encode transaction types
df = pd.get_dummies(df, columns=["type"], dtype=int)

# Remove account identifiers
df = df.drop(columns=["nameOrig", "nameDest"])

# Separate features and target
X = df.drop("isFraud", axis=1)
y = df["isFraud"]

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Match the model's expected feature order
X_test = X_test[model.feature_names_in_]

print("Evaluating model...")

y_pred = model.predict(X_test)

# Calculate metrics
metrics = {
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "f1_score": round(float(f1_score(y_test, y_pred)), 4)
}

# Confusion matrix: [TN, FP], [FN, TP]
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

metrics["confusion_matrix"] = cm.tolist()

# Save evaluation results
with open("dataset/model_evaluation.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nMODEL EVALUATION RESULTS")
print("-----------------------")
print("Accuracy :", metrics["accuracy"])
print("Precision:", metrics["precision"])
print("Recall   :", metrics["recall"])
print("F1 Score :", metrics["f1_score"])

print("\nCONFUSION MATRIX")
print(cm)

print("\nEvaluation results saved to dataset/model_evaluation.json")
