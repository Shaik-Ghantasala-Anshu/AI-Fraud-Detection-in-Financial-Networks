
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("Loading training dataset...")

df = pd.read_csv("dataset/training_sample.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Convert transaction type into numerical columns
print("\nEncoding transaction types...")

df = pd.get_dummies(df, columns=["type"], dtype=int)

# Remove account identifiers
df = df.drop(columns=["nameOrig", "nameDest"])

# Separate features and target
X = df.drop("isFraud", axis=1)
y = df["isFraud"]

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nModel training completed!")

# Model Evaluation
print("\nEvaluating model...")

y_pred = model.predict(X_test)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

# FEATURE IMPORTANCE
print("\nCalculating Feature Importance...")

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RESULTS:")
print(importance_df)

# Save Feature Importance CSV
os.makedirs("models", exist_ok=True)

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")

# Save trained model
print("\nSaving trained model...")

joblib.dump(model, "models/fraud_detection_model.pkl")

print("Model saved successfully!")
