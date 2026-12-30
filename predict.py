
import pandas as pd
import joblib
import shap

print("Loading fraud detection model...")

model = joblib.load("models/fraud_detection_model.pkl")

print("Model loaded successfully!")

print("\nEnter transaction details")

step = int(input("Transaction step: "))

transaction_type = input(
    "Transaction type (CASH_OUT / TRANSFER / PAYMENT / CASH_IN / DEBIT): "
).upper()

amount = float(input("Transaction amount: "))

oldbalanceOrg = float(input("Sender's old balance: "))
newbalanceOrig = float(input("Sender's new balance: "))

oldbalanceDest = float(input("Receiver's old balance: "))
newbalanceDest = float(input("Receiver's new balance: "))

# Prepare input data
data = {
    "step": step,
    "amount": amount,
    "oldbalanceOrg": oldbalanceOrg,
    "newbalanceOrig": newbalanceOrig,
    "oldbalanceDest": oldbalanceDest,
    "newbalanceDest": newbalanceDest,
    "isFlaggedFraud": 0,
    "type_CASH_IN": 0,
    "type_CASH_OUT": 0,
    "type_DEBIT": 0,
    "type_PAYMENT": 0,
    "type_TRANSFER": 0
}

# Encode transaction type
column_name = "type_" + transaction_type

if column_name in data:
    data[column_name] = 1
else:
    print("Invalid transaction type!")
    exit()

# Convert to DataFrame
input_df = pd.DataFrame([data])

# Arrange columns exactly as model expects
input_df = input_df[model.feature_names_in_]

# Predict
prediction = model.predict(input_df)[0]

probability = model.predict_proba(input_df)[0][1]

# ==========================================
# SHAP INDIVIDUAL TRANSACTION EXPLAINABILITY
# ==========================================

print("\nCalculating SHAP explanation...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(input_df)

# Extract SHAP values for the fraud class (class 1)
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1][0]

elif len(shap_values.shape) == 3:
    fraud_shap_values = shap_values[0, :, 1]

else:
    fraud_shap_values = shap_values[0]

# Extract base value for fraud class
base_value = explainer.expected_value

if isinstance(base_value, (list, tuple)):
    base_value = base_value[1]

elif hasattr(base_value, "shape") and len(base_value.shape) > 0:
    if base_value.shape[0] > 1:
        base_value = base_value[1]
    else:
        base_value = base_value[0]

# Create explanation DataFrame
explanation_df = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Transaction_Value": input_df.iloc[0].values,
    "SHAP_Contribution": fraud_shap_values
})

# Sort by strongest contribution
explanation_df["Absolute_Contribution"] = (
    explanation_df["SHAP_Contribution"].abs()
)

explanation_df = explanation_df.sort_values(
    by="Absolute_Contribution",
    ascending=False
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== FRAUD DETECTION RESULT ==========")

if prediction == 1:
    print("WARNING: FRAUDULENT TRANSACTION DETECTED!")
else:
    print("TRANSACTION APPEARS NORMAL.")

print(f"Fraud Probability: {probability * 100:.2f}%")

print("\n========== SHAP EXPLANATION ==========")

print(f"Base Value: {float(base_value):.4f}")

print("\nTop 5 Individual Transaction Factors:")

for index, row in explanation_df.head(5).iterrows():

    contribution = row["SHAP_Contribution"]

    if contribution > 0:
        direction = "PUSHES TOWARD FRAUD"
    elif contribution < 0:
        direction = "PUSHES TOWARD NORMAL"
    else:
        direction = "NO CONTRIBUTION"

    print(
        f"\nFeature: {row['Feature']}"
        f"\nTransaction Value: {row['Transaction_Value']}"
        f"\nSHAP Contribution: {contribution:.6f}"
        f"\nDirection: {direction}"
    )

print("\n===========================================")
