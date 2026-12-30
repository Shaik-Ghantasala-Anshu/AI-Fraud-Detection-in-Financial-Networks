from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import shap
import json
import os
import csv
import smtplib
import qrcode
import hashlib
from reportlab.platypus import Image
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from io import BytesIO, StringIO
from flask import send_file, make_response
from dotenv import load_dotenv
from email_config import EMAIL_ADDRESS, EMAIL_PASSWORD, SMTP_SERVER, SMTP_PORT, ALERT_RECEIVER
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
load_dotenv()
app = Flask(__name__)

print("Loading fraud detection model...")
model = joblib.load("models/fraud_detection_model.pkl")
print("Model loaded successfully!")

# --------------------------------------------------
# PREDICTION HISTORY FILE
# --------------------------------------------------

HISTORY_FILE = "dataset/prediction_history.csv"
# FRAUD CASE MANAGEMENT FILE
FRAUD_CASES_FILE = "dataset/fraud_cases.json"
HASH_FILE = "dataset/report_hashes.json"
HISTORY_COLUMNS = [
    "prediction_id", "date_time", "step", "transaction_type", "amount",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "prediction", "status", "fraud_probability", "risk_level", "risk_score",
    "rule_based_score", "risk_indicators"
]

# --------------------------------------------------
# FRAUD CASE MANAGEMENT FUNCTIONS
# --------------------------------------------------

def load_fraud_cases():
    if os.path.exists(FRAUD_CASES_FILE):
        with open(FRAUD_CASES_FILE, "r") as file:
            return json.load(file)
    return {}


def save_fraud_cases(cases):
    with open(FRAUD_CASES_FILE, "w") as file:
        json.dump(cases, file, indent=4)


# --------------------------------------------------
# FUNCTION: SAVE PREDICTION HISTORY
# --------------------------------------------------

def save_prediction_history(record):
    os.makedirs("dataset", exist_ok=True)

    history_df = pd.DataFrame([record], columns=HISTORY_COLUMNS)

    if os.path.exists(HISTORY_FILE):
        history_df.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
    else:
        history_df.to_csv(HISTORY_FILE, index=False)


# --------------------------------------------------
# FUNCTION: LOAD PREDICTION HISTORY
# --------------------------------------------------

def load_prediction_history():
    try:
        if not os.path.exists(HISTORY_FILE):
            return []

        df = pd.read_csv(HISTORY_FILE)

        if df.empty:
            return []

        df = df.fillna("")
        history = df.to_dict(orient="records")
        history.reverse()
        return history

    except pd.errors.EmptyDataError:
        return []

    except Exception as e:
        print("History Loading Error:", repr(e))
        return []


# --------------------------------------------------
# FUNCTION: LOAD DASHBOARD ANALYTICS
# --------------------------------------------------

def load_analytics():
    with open("dataset/analytics_summary.json", "r") as file:
        analytics = json.load(file)
    return analytics


# --------------------------------------------------
# FUNCTION: LOAD TIME STEP STATISTICS
# --------------------------------------------------

def load_time_step_statistics():
    analytics = load_analytics()
    statistics = analytics.get("time_statistics", [])

    if isinstance(statistics, dict):
        statistics = [
            {"step": int(step), **values}
            for step, values in statistics.items()
        ]

    return statistics


# --------------------------------------------------
# FUNCTION: LOAD RECENT TRANSACTIONS
# --------------------------------------------------

def load_recent_transactions():
    df = pd.read_csv("dataset/processed_sample.csv")

    df["isFraud"] = pd.to_numeric(
        df["isFraud"], errors="coerce"
    ).fillna(0).astype(int)

    fraud_df = df[df["isFraud"] == 1].copy()
    normal_df = df[df["isFraud"] == 0].copy()

    fraud_df = fraud_df.tail(10)
    normal_df = normal_df.tail(90)

    recent_df = pd.concat([fraud_df, normal_df], axis=0)
    recent_df = recent_df.sort_index(ascending=False)

    recent_transactions = []

    transaction_types = [
        "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
    ]

    for index, row in recent_df.iterrows():
        transaction_type = "UNKNOWN"

        for t_type in transaction_types:
            column_name = "type_" + t_type

            if column_name in row.index and row[column_name] == 1:
                transaction_type = t_type
                break

        fraud_status = "FRAUD" if row["isFraud"] == 1 else "NORMAL"

        recent_transactions.append({
            "id": f"TXN-{index + 1:06d}",
            "type": transaction_type,
            "amount": float(row["amount"]),
            "status": fraud_status,
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"])
        })

    return recent_transactions


# --------------------------------------------------
# HOME / DASHBOARD
# --------------------------------------------------

@app.route("/")
def home():
    analytics = load_analytics()
    recent_transactions = load_recent_transactions()
    time_step_statistics = load_time_step_statistics()

    return render_template(
        "index.html",
        analytics=analytics,
        recent_transactions=recent_transactions,
        time_step_statistics=time_step_statistics
    )


# --------------------------------------------------
# FRAUD PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    try:
        step = int(request.form["step"])
        transaction_type = request.form["type"].upper()
        amount = float(request.form["amount"])
        oldbalanceOrg = float(request.form["oldbalanceOrg"])
        newbalanceOrig = float(request.form["newbalanceOrig"])
        oldbalanceDest = float(request.form["oldbalanceDest"])
        newbalanceDest = float(request.form["newbalanceDest"])

        # Prepare ML model input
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

        column_name = "type_" + transaction_type

        if column_name not in data:
            return "Invalid transaction type", 400

        data[column_name] = 1

        input_df = pd.DataFrame([data])
        input_df = input_df[model.feature_names_in_]

        # ML model prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        fraud_probability = round(probability * 100, 2)
        risk_score = round(fraud_probability)

        # Prediction result
        if prediction == 1:
            result = "Fraudulent Transaction Detected"
            status = "fraud"
            prediction_status = "FRAUD"
        else:
            result = "Transaction Appears Normal"
            status = "normal"
            prediction_status = "NORMAL"

        
        # Risk level calculation
        if fraud_probability >= 70:
            risk_level = "HIGH"
            risk_color = "fraud"

        elif fraud_probability >= 30:
            risk_level = "MEDIUM"
            risk_color = "medium"

        else:
            risk_level = "LOW"
            risk_color = "normal"


        # Rule-based risk indicators
        risk_indicators = []

        if transaction_type in ["CASH_OUT", "TRANSFER"]:
            risk_indicators.append(
                "Cash-out or transfer transaction type: "
                "this type may require closer review."
            )

        if amount >= 100000:
            risk_indicators.append(
                "High transaction amount: the amount is at least 100,000."
            )

        # Balance analysis
        sender_balance_change = oldbalanceOrg - newbalanceOrig
        receiver_balance_change = newbalanceDest - oldbalanceDest
        tolerance = max(1, amount * 0.01)

        sender_mismatch = abs(sender_balance_change - amount) > tolerance
        receiver_mismatch = abs(receiver_balance_change - amount) > tolerance

        if sender_mismatch:
            risk_indicators.append(
                "Sender balance change does not closely match "
                "the transaction amount."
            )

        if receiver_mismatch:
            risk_indicators.append(
                "Receiver balance change does not closely match "
                "the transaction amount."
            )

        if not risk_indicators:
            risk_indicators.append(
                "No obvious rule-based warning indicators were found."
            )

        # Advanced risk breakdown
        risk_breakdown = []
        rule_based_score = 0

        # Transaction Type Risk
        if transaction_type in ["CASH_OUT", "TRANSFER"]:
            type_score = 20
            type_description = (
                "Cash-out or transfer may require closer review."
            )
        else:
            type_score = 0
            type_description = "No type-based warning from this rule."

        rule_based_score += type_score
        risk_breakdown.append({
            "factor": "Transaction Type",
            "score": type_score,
            "description": type_description
        })

        # Transaction Amount Risk
        if amount >= 100000:
            amount_score = 25
            amount_description = "Transaction amount is at least ₹100,000."
        else:
            amount_score = 0
            amount_description = "Transaction amount is below ₹100,000."

        rule_based_score += amount_score
        risk_breakdown.append({
            "factor": "Transaction Amount",
            "score": amount_score,
            "description": amount_description
        })

        # Sender Balance Mismatch Risk
        if sender_mismatch:
            sender_score = 30
            sender_description = (
                "Sender balance change differs from transaction amount."
            )
        else:
            sender_score = 0
            sender_description = (
                "Sender balance change closely matches the amount."
            )

        rule_based_score += sender_score
        risk_breakdown.append({
            "factor": "Sender Balance",
            "score": sender_score,
            "description": sender_description
        })

        # Receiver Balance Mismatch Risk
        if receiver_mismatch:
            receiver_score = 25
            receiver_description = (
                "Receiver balance change differs from transaction amount."
            )
        else:
            receiver_score = 0
            receiver_description = (
                "Receiver balance change closely matches the amount."
            )

        rule_based_score += receiver_score
        risk_breakdown.append({
            "factor": "Receiver Balance",
            "score": receiver_score,
            "description": receiver_description
        })

        rule_based_score = min(rule_based_score, 100)
                # SHAP explanation for this transaction
        
        # SHAP explanation for this transaction
        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(input_df)

        # Identify the fraud class (class 1)
        fraud_class_index = 1

        if hasattr(model, "classes_"):
            model_classes = list(model.classes_)

            if 1 in model_classes:
                fraud_class_index = model_classes.index(1)

        # Handle SHAP values returned as a list
        if isinstance(shap_values, list):
            shap_values = shap_values[fraud_class_index]

        # Convert SHAP output into a NumPy array
        shap_values = np.asarray(shap_values)

        # Handle multiple output classes
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, fraud_class_index]

        # Select the current transaction
        if shap_values.ndim == 2:
            shap_values = shap_values[0]

        shap_explanation = []

        for feature, value in zip(input_df.columns, shap_values):
            shap_explanation.append({
                "feature": feature,
                "shap_value": float(value)
            })

        # Save prediction history
        prediction_id = datetime.now().strftime(
            "PRED-%Y%m%d-%H%M%S-%f"
        )
        date_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                # Save SHAP explanation for this prediction
        shap_file = "dataset/shap_explanations.json"

        if os.path.exists(shap_file):
            with open(shap_file, "r") as file:
                shap_data = json.load(file)
        else:
            shap_data = {}

        shap_data[prediction_id] = shap_explanation

        with open(shap_file, "w") as file:
            json.dump(shap_data, file, indent=4)
        history_record = {
            "prediction_id": prediction_id,
            "date_time": date_time,
            "step": step,
            "transaction_type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "prediction": int(prediction),
            "status": prediction_status,
            "fraud_probability": fraud_probability,
            "risk_level": risk_level,
            "risk_score": risk_score,
            "rule_based_score": rule_based_score,
            "risk_indicators": json.dumps(risk_indicators)
        }

        save_prediction_history(history_record)
                        # Save original SHA-256 hash for report integrity verification

        saved_record = pd.Series(history_record)

        transaction_data = json.dumps(
            saved_record.to_dict(),
            sort_keys=True,
            default=str
        )

        report_hash = hashlib.sha256(
            transaction_data.encode("utf-8")
        ).hexdigest()

        if os.path.exists(HASH_FILE):
            with open(HASH_FILE, "r") as file:
                saved_hashes = json.load(file)
        else:
            saved_hashes = {}

        saved_hashes[prediction_id] = report_hash

        with open(HASH_FILE, "w") as file:
            json.dump(saved_hashes, file, indent=4)
        # --------------------------------------------------
        # AUTOMATIC FRAUD CASE CREATION
        # --------------------------------------------------

        if prediction == 1:

            fraud_cases = load_fraud_cases()

            fraud_cases[prediction_id] = {
                "prediction_id": prediction_id,
                "date_time": date_time,
                "transaction_type": transaction_type,
                "amount": amount,
                "risk_level": risk_level,
                "fraud_probability": fraud_probability,
                "case_status": "Pending",
                "investigation_notes": ""
            }

            save_fraud_cases(fraud_cases)

            print("Fraud case created:", prediction_id)

        print("Prediction saved:", prediction_id)
        
        # Send automatic email alert for fraudulent transactions
        if prediction == 1:
            send_fraud_alert_email(
                prediction_id=prediction_id,
                transaction_type=transaction_type,
                amount=amount,
                fraud_probability=fraud_probability,
                risk_level=risk_level
            )

        # Automatic redirect to transaction details
        return redirect(
            url_for("prediction_details", prediction_id=prediction_id)
        )

    except ValueError:
        return "Please enter valid numeric values.", 400

    except Exception as e:
        print("Prediction Error:", repr(e))
        return "An error occurred while analyzing the transaction.", 500



# --------------------------------------------------
# FRAUD PREDICTION HISTORY PAGE
# --------------------------------------------------

@app.route("/history")
def history():
    prediction_history = load_prediction_history()
    total_predictions = len(prediction_history)

    fraud_predictions = sum(
        str(record.get("status", "")).upper() == "FRAUD"
        for record in prediction_history
    )

    normal_predictions = total_predictions - fraud_predictions

    return render_template(
        "history.html",
        prediction_history=prediction_history,
        total_predictions=total_predictions,
        fraud_predictions=fraud_predictions,
        normal_predictions=normal_predictions
    )



@app.route("/alerts")
def fraud_alerts():
    alerts_data = {
        "total_alerts": 0,
        "high_risk": 0,
        "medium_risk": 0,
        "total_amount": 0.0,
        "alerts": []
    }

    try:
        if os.path.exists(HISTORY_FILE):
            history_df = pd.read_csv(HISTORY_FILE)

            if not history_df.empty:
                # Select only fraudulent transactions
                fraud_df = history_df[
                    history_df["status"].astype(str).str.upper() == "FRAUD"
                ].copy()

                alerts = []

                for _, row in fraud_df.iterrows():

                    fraud_probability = float(
                        row.get("fraud_probability", 0) or 0
                    )

                    # Recalculate risk level consistently
                    if fraud_probability >= 70:
                        risk_level = "HIGH"
                    elif fraud_probability >= 30:
                        risk_level = "MEDIUM"
                    else:
                        risk_level = "LOW"

                    alerts.append({
                        "prediction_id": str(row.get("prediction_id", "N/A")),
                        "transaction_type": str(row.get("transaction_type", "N/A")),
                        "amount": float(row.get("amount", 0)),
                        "probability": fraud_probability,
                        "risk_level": risk_level
                    })

                alerts_data["alerts"] = alerts
                alerts_data["total_alerts"] = len(alerts)

                alerts_data["high_risk"] = sum(
                    1 for alert in alerts
                    if alert["risk_level"] == "HIGH"
                )

                alerts_data["medium_risk"] = sum(
                    1 for alert in alerts
                    if alert["risk_level"] == "MEDIUM"
                )

                alerts_data["total_amount"] = sum(
                    alert["amount"] for alert in alerts
                )

    except Exception as e:
        print("Fraud alerts error:", repr(e))

    return render_template(
        "alerts.html",
        alerts_data=alerts_data
    )

# --------------------------------------------------
# INDIVIDUAL PREDICTION DETAILS PAGE
# --------------------------------------------------


@app.route("/history/<prediction_id>")
def prediction_details(prediction_id):
    try:
        if not os.path.exists(HISTORY_FILE):
            return "Prediction history is not available.", 404

        df = pd.read_csv(HISTORY_FILE)

        if df.empty:
            return "No prediction records found.", 404

        df["prediction_id"] = df["prediction_id"].astype(str)

        matching_record = df[df["prediction_id"] == prediction_id]

        if matching_record.empty:
            return "Prediction record not found.", 404

        record = matching_record.iloc[0].fillna("").to_dict()

        try:
            risk_indicators = json.loads(
                record.get("risk_indicators", "[]")
            )

            if not isinstance(risk_indicators, list):
                risk_indicators = []

        except (json.JSONDecodeError, TypeError):
            risk_indicators = []

        # Load SHAP explanation for this prediction
        shap_file = "dataset/shap_explanations.json"
        shap_explanation = []

        if os.path.exists(shap_file):
            with open(shap_file, "r") as file:
                shap_data = json.load(file)

            shap_explanation = shap_data.get(
                prediction_id, []
            )

        if str(record.get("status", "")).upper() == "FRAUD":
            result = "Fraudulent Transaction Detected"
            status_class = "fraud"
        else:
            result = "Transaction Appears Normal"
            status_class = "normal"

        return render_template(
            "prediction_details.html",
            record=record,
            risk_indicators=risk_indicators,
            result=result,
            status_class=status_class,
            shap_explanation=shap_explanation
        )

    except Exception as e:
        print("Prediction Details Error:", repr(e))
        return "An error occurred while loading prediction details.", 500
    # --------------------------------------------------
# FRAUD REPORT QR VERIFICATION
# --------------------------------------------------


@app.route("/verify_transaction/<prediction_id>")
def verify_transaction(prediction_id):
    try:
        # Check prediction history file
        if not os.path.exists(HISTORY_FILE):
            return "Prediction history is not available.", 404

        # Load transaction history
        df = pd.read_csv(HISTORY_FILE)
        df["prediction_id"] = df["prediction_id"].astype(str)

        matching_record = df[
            df["prediction_id"] == prediction_id
        ]

        if matching_record.empty:
            return "Transaction record not found.", 404

        # Get original transaction data before filling missing values
        original_record = matching_record.iloc[0]

        transaction_data = json.dumps(
            original_record.to_dict(),
            sort_keys=True,
            default=str
        )

        # Calculate current SHA-256 hash
        calculated_hash = hashlib.sha256(
            transaction_data.encode("utf-8")
        ).hexdigest()

        # Load stored original hashes
        if not os.path.exists(HASH_FILE):
            verification_status = "HASH NOT FOUND"
        else:
            with open(HASH_FILE, "r") as hash_file:
                saved_hashes = json.load(hash_file)

            original_hash = saved_hashes.get(prediction_id)

            if original_hash is None:
                verification_status = "HASH NOT FOUND"

            elif calculated_hash == original_hash:
                verification_status = "VERIFIED"

            else:
                verification_status = "INTEGRITY FAILED"

        # Prepare record for displaying in HTML
        record = original_record.fillna("").to_dict()

        return render_template(
            "verify_transaction.html",
            record=record,
            verification_status=verification_status
        )

    except Exception as e:
        print("Verification Error:", repr(e))
        return "An error occurred during verification.", 500

# --------------------------------------------------
# NETWORK PAGE - INTERACTIVE FINANCIAL NETWORK
# WITH SUSPICIOUS ACCOUNT DETECTION
# --------------------------------------------------

@app.route("/network")
def network():
    try:
        file_path = "dataset/PS_20174392719_1491204439457_log.csv"
        collected_data = []
        chunksize = 200000

        for chunk in pd.read_csv(file_path, chunksize=chunksize):
            fraud_df = chunk[chunk["isFraud"] == 1]
            normal_df = chunk[chunk["isFraud"] == 0]

            fraud_sample = fraud_df.head(30)
            normal_sample = normal_df.sample(
                n=min(100, len(normal_df)),
                random_state=42
            )

            collected_data.append(fraud_sample)
            collected_data.append(normal_sample)

            if sum(len(df) for df in collected_data) >= 400:
                break

        if not collected_data:
            return "No transaction data available."

        df = pd.concat(collected_data, ignore_index=True)
        df = df.drop_duplicates()

        nodes = {}
        edges = []
        fraud_counts = {}

        # Identify fraud accounts
        for _, row in df.iterrows():
            source = str(row["nameOrig"])
            target = str(row["nameDest"])
            fraud_status = int(row["isFraud"])

            if fraud_status == 1:
                fraud_counts[source] = fraud_counts.get(source, 0) + 1
                fraud_counts[target] = fraud_counts.get(target, 0) + 1

        # Create account nodes and transaction edges
        for _, row in df.iterrows():
            source = str(row["nameOrig"])
            target = str(row["nameDest"])
            amount = float(row["amount"])
            fraud_status = int(row["isFraud"])

            for account in [source, target]:
                if account not in nodes:
                    fraud_count = fraud_counts.get(account, 0)

                    nodes[account] = {
                        "id": account,
                        "label": account[:10],
                        "fraud": fraud_count > 0,
                        "fraud_count": fraud_count,
                        "suspicious": fraud_count >= 1
                    }

            edges.append({
                "source": source,
                "target": target,
                "amount": amount,
                "fraud": fraud_status,
                "color": "#ef4444" if fraud_status == 1 else "#38bdf8"
            })

        network_data = {
            "nodes": list(nodes.values()),
            "edges": edges
        }

        total_transactions = len(edges)
        fraud_transactions = sum(edge["fraud"] == 1 for edge in edges)
        normal_transactions = total_transactions - fraud_transactions
        suspicious_accounts = sum(
            node["suspicious"] for node in network_data["nodes"]
        )

        return render_template(
            "network.html",
            network_data=network_data,
            total_transactions=total_transactions,
            fraud_transactions=fraud_transactions,
            normal_transactions=normal_transactions,
            total_accounts=len(nodes),
            suspicious_accounts=suspicious_accounts
        )

    except Exception as e:
        print("Network Visualization Error:", repr(e))
        return "An error occurred while generating the financial network.", 500


# --------------------------------------------------
# MODEL EVALUATION PAGE
# --------------------------------------------------

@app.route("/evaluation")
def evaluation():
    with open("dataset/model_evaluation.json", "r") as file:
        metrics = json.load(file)

    return render_template("evaluation.html", metrics=metrics)


# --------------------------------------------------
# PDF DOWNLOAD - TRANSACTION DETAILS
# --------------------------------------------------


# --------------------------------------------------
# PDF DOWNLOAD - TRANSACTION DETAILS WITH QR CODE
# --------------------------------------------------

@app.route("/download_pdf/<prediction_id>")
def download_pdf(prediction_id):
    try:
        df = pd.read_csv(HISTORY_FILE)
        df["prediction_id"] = df["prediction_id"].astype(str)

        record = df[df["prediction_id"] == prediction_id]

        if record.empty:
            return "Prediction record not found", 404

        record = record.iloc[0]
        buffer = BytesIO()

        # Generate QR Code URL for this transaction
        transaction_url = url_for(
           "verify_transaction",
            prediction_id=prediction_id,
            _external=True
        )

        # Generate QR Code in memory
        qr = qrcode.make(transaction_url)
        qr_buffer = BytesIO()
        qr.save(qr_buffer, format="PNG")
        qr_buffer.seek(0)

        # Create PDF
        pdf = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )

        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph(
            "<b>AI Fraud Detection in Financial Networks</b>",
            styles["Title"]
        ))
        story.append(Spacer(1, 20))

        story.append(Paragraph(
            "<b>Transaction Details Report</b>",
            styles["Heading2"]
        ))
        story.append(Spacer(1, 12))

        # Transaction details table
        details = [
            ["Field", "Value"],
            ["Prediction ID", str(record["prediction_id"])],
            ["Date & Time", str(record["date_time"])],
            ["Transaction Type", str(record["transaction_type"])],
            ["Transaction Amount", str(record["amount"])],
            ["Prediction", str(record["status"])],
            ["Fraud Probability", str(record["fraud_probability"]) + "%"],
            ["Risk Level", str(record["risk_level"])],
            ["ML Risk Score", str(record["risk_score"]) + "/100"],
            ["Rule-Based Score", str(record["rule_based_score"]) + "/100"],
            ["Step", str(record["step"])],
            ["Sender Old Balance", str(record["oldbalanceOrg"])],
            ["Sender New Balance", str(record["newbalanceOrig"])],
            ["Receiver Old Balance", str(record["oldbalanceDest"])],
            ["Receiver New Balance", str(record["newbalanceDest"])]
        ]

        table = Table(details, colWidths=[200, 280])

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.append(table)
        

        # --------------------------------------------------
        # SHA-256 REPORT INTEGRITY HASH
        # --------------------------------------------------

        transaction_data = json.dumps(
            record.to_dict(),
            sort_keys=True,
            default=str
        )

        report_hash = hashlib.sha256(
            transaction_data.encode("utf-8")
        ).hexdigest()
                # Load the original SHA-256 hash
        if os.path.exists(HASH_FILE):
            with open(HASH_FILE, "r") as hash_file:
                saved_hashes = json.load(hash_file)
        else:
            saved_hashes = {}

        original_hash = saved_hashes.get(prediction_id)

        if original_hash:
            report_hash = original_hash
        # Split hash into lines for PDF display
        hash_display = "<br/>".join(
            report_hash[i:i + 32]
            for i in range(0, len(report_hash), 32)
        )

        story.append(Spacer(1, 20))

        story.append(Paragraph(
            "<b>Report Integrity Verification</b>",
            styles["Heading2"]
        ))

        story.append(Spacer(1, 10))

        story.append(Paragraph(
            "<b>SHA-256 Hash:</b>",
            styles["Normal"]
        ))

        story.append(Spacer(1, 5))

        story.append(Paragraph(
            hash_display,
            styles["Code"]
        ))

        story.append(Spacer(1, 10))

        story.append(Paragraph(
            "This SHA-256 hash represents the transaction data "
            "used to generate this report.",
            styles["Normal"]
        ))

        story.append(Spacer(1, 20))
        # Risk Indicators
        story.append(Paragraph(
            "<b>Risk Indicators</b>",
            styles["Heading2"]
        ))
        story.append(Spacer(1, 10))

        try:
            indicators = json.loads(str(record["risk_indicators"]))

            if indicators:
                for indicator in indicators:
                    story.append(Paragraph(
                        "• " + str(indicator),
                        styles["Normal"]
                    ))
                    story.append(Spacer(1, 5))
            else:
                story.append(Paragraph(
                    "No risk indicators recorded.",
                    styles["Normal"]
                ))

        except Exception:
            story.append(Paragraph(
                str(record["risk_indicators"]),
                styles["Normal"]
            ))

        # QR Code Section
        story.append(Spacer(1, 20))

        story.append(Paragraph(
            "<b>Scan QR Code to View Transaction Details</b>",
            styles["Heading2"]
        ))

        story.append(Spacer(1, 10))

        qr_image = Image(
            qr_buffer,
            width=130,
            height=130
        )

        story.append(qr_image)
        story.append(Spacer(1, 8))

        story.append(Paragraph(
            "Transaction ID: " + str(prediction_id),
            styles["Normal"]
        ))

        # Build PDF
        pdf.build(story)

        buffer.seek(0)

        return send_file(
            buffer,
            as_attachment=True,
            download_name=f"{prediction_id}.pdf",
            mimetype="application/pdf"
        )

    except Exception as e:
        print("PDF generation error:", repr(e))
        return f"Error generating PDF: {e}", 500


# --------------------------------------------------
# CSV EXPORT - PREDICTION HISTORY
# --------------------------------------------------

@app.route("/export_history")
def export_history():
    try:
        df = pd.read_csv(HISTORY_FILE)
        output = StringIO()

        writer = csv.DictWriter(
            output,
            fieldnames=df.columns.tolist()
        )

        writer.writeheader()
        writer.writerows(df.to_dict(orient="records"))

        response = make_response(output.getvalue())
        response.headers["Content-Disposition"] = (
            "attachment; filename=fraud_prediction_history.csv"
        )
        response.headers["Content-Type"] = "text/csv; charset=utf-8"

        return response

    except Exception as e:
        print("CSV export error:", e)
        return f"Error exporting history: {e}", 500


# --------------------------------------------------
# ADVANCED FRAUD ANALYTICS DASHBOARD
# --------------------------------------------------


@app.route("/analytics")
def advanced_analytics():
    try:
        prediction_history = load_prediction_history()

        # Status distribution
        status_counts = {"FRAUD": 0, "NORMAL": 0}

        # Risk-level distribution
        risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}

        # Transaction-type distribution
        type_counts = {}

        # Probability bins
        probability_bins = {
            "0–4%": 0,
            "5–19%": 0,
            "20–49%": 0,
            "50–79%": 0,
            "80–100%": 0
        }

        total_amount = 0.0
        total_fraud_amount = 0.0
        fraud_count = 0

        for record in prediction_history:

            # Status distribution
            status_value = str(
                record.get("status", "NORMAL")
            ).upper()

            if status_value not in status_counts:
                status_value = "NORMAL"

            status_counts[status_value] += 1

            # Fraud probability
            try:
                probability = float(
                    record.get("fraud_probability", 0) or 0
                )
            except (ValueError, TypeError):
                probability = 0.0

            # Calculate risk level from probability
            if probability >= 70:
                risk_value = "HIGH"
            elif probability >= 30:
                risk_value = "MEDIUM"
            else:
                risk_value = "LOW"

            risk_counts[risk_value] += 1

            # Transaction-type distribution
            type_value = str(
                record.get("transaction_type", "UNKNOWN")
            ).upper()

            type_counts[type_value] = (
                type_counts.get(type_value, 0) + 1
            )

            # Probability distribution
            if probability < 5:
                probability_bins["0–4%"] += 1
            elif probability < 20:
                probability_bins["5–19%"] += 1
            elif probability < 50:
                probability_bins["20–49%"] += 1
            elif probability < 80:
                probability_bins["50–79%"] += 1
            else:
                probability_bins["80–100%"] += 1

            # Transaction amount
            try:
                amount_value = float(
                    record.get("amount", 0) or 0
                )
            except (ValueError, TypeError):
                amount_value = 0.0

            total_amount += amount_value

            if status_value == "FRAUD":
                fraud_count += 1
                total_fraud_amount += amount_value

        # Total predictions
        total_predictions = len(prediction_history)

        fraud_percentage = (
            round((fraud_count / total_predictions) * 100, 2)
            if total_predictions else 0
        )

        # Analytics data
        analytics_data = {
            "total_predictions": total_predictions,
            "fraud_count": status_counts["FRAUD"],
            "normal_count": status_counts["NORMAL"],
            "fraud_percentage": fraud_percentage,
            "total_amount": round(total_amount, 2),
            "fraud_amount": round(total_fraud_amount, 2),
            "status_counts": status_counts,
            "risk_counts": risk_counts,
            "type_counts": type_counts,
            "probability_bins": probability_bins
        }

        return render_template(
            "analytics.html",
            analytics_data=analytics_data
        )

    except Exception as e:
        print("Advanced Analytics Error:", repr(e))
        return "An error occurred while generating advanced analytics.", 500


def save_email_alert_log(
    prediction_id,
    transaction_type,
    amount,
    fraud_probability,
    risk_level,
    email_status
):
    log_file = "email_alert_logs.csv"

    log_record = {
        "prediction_id": prediction_id,
        "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_type": transaction_type,
        "amount": amount,
        "fraud_probability": fraud_probability,
        "risk_level": risk_level,
        "email_status": email_status
    }

    file_exists = os.path.exists(log_file)

    with open(log_file, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=log_record.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(log_record)


def send_fraud_alert_email(
    prediction_id,
    transaction_type,
    amount,
    fraud_probability,
    risk_level
):
    try:
        # Load saved email settings
        settings_file = "email_settings.json"

        settings = {
            "email_enabled": True,
            "receiver_email": ALERT_RECEIVER,
            "threshold": 70
        }

        if os.path.exists(settings_file):
            with open(settings_file, "r", encoding="utf-8") as file:
                saved_settings = json.load(file)

                settings.update(saved_settings)

        # Check whether email alerts are enabled
        if not settings.get("email_enabled", True):
            print("Email alerts are disabled in settings.")
            return False

        # Check fraud probability threshold
        threshold = float(settings.get("threshold", 70))

        if fraud_probability < threshold:
            print(
                f"Email alert skipped. Fraud probability "
                f"{fraud_probability:.2f}% is below threshold "
                f"{threshold:.2f}%."
            )
            return False

        # Get receiver email from saved settings
        receiver_email = settings.get(
            "receiver_email",
            ALERT_RECEIVER
        )

        if not receiver_email:
            print("Receiver email is not configured.")
            return False

        # Check Gmail credentials
        if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
            print("Email credentials are not configured.")
            return False

        # Prepare email
        subject = f"🚨 Fraud Alert - {risk_level} Risk Detected"

        body = f"""
AI FRAUD DETECTION SYSTEM

A suspicious transaction has been detected.

Prediction ID: {prediction_id}
Transaction Type: {transaction_type}
Transaction Amount: ₹{amount}
Fraud Probability: {fraud_probability:.2f}%
Risk Level: {risk_level}

Configured Fraud Threshold: {threshold:.2f}%

Please review this transaction immediately.

This is an automated alert from your AI Fraud Detection Project.
"""

        message = MIMEMultipart()
        message["From"] = EMAIL_ADDRESS
        message["To"] = receiver_email
        message["Subject"] = subject

        message.attach(MIMEText(body, "plain"))

        # Send email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            server.send_message(message)

        print("Fraud alert email sent successfully!")

        # Save successful email log
        save_email_alert_log(
            prediction_id,
            transaction_type,
            amount,
            fraud_probability,
            risk_level,
            "SENT"
        )

        return True

    except Exception as e:
        print("Email sending error:", e)

        # Save failed email log
        save_email_alert_log(
            prediction_id,
            transaction_type,
            amount,
            fraud_probability,
            risk_level,
            "FAILED"
        )

        return False


@app.route("/email-logs")
def email_logs():
    email_data = {
        "total_alerts": 0,
        "successful": 0,
        "failed": 0,
        "logs": []
    }

    log_file = "email_alert_logs.csv"

    try:
        if os.path.exists(log_file):
            logs_df = pd.read_csv(log_file)

            if not logs_df.empty:
                logs = logs_df.to_dict(orient="records")

                email_data["logs"] = logs
                email_data["total_alerts"] = len(logs)

                email_data["successful"] = sum(
                    1 for log in logs
                    if str(log.get("email_status", "")).upper() == "SENT"
                )

                email_data["failed"] = sum(
                    1 for log in logs
                    if str(log.get("email_status", "")).upper() == "FAILED"
                )

    except Exception as e:
        print("Email Logs Error:", repr(e))

    return render_template(
        "email_logs.html",
        email_data=email_data
    )


@app.route("/email-settings", methods=["GET", "POST"])
def email_settings():
    message = ""

    # Default settings
    settings = {
        "email_enabled": True,
        "receiver_email": "",
        "threshold": 70.0
    }

    # Load existing settings
    try:
        with open("email_settings.json", "r", encoding="utf-8") as file:
            saved_settings = json.load(file)

            settings.update(saved_settings)

    except (FileNotFoundError, json.JSONDecodeError):
        pass

    if request.method == "POST":

        email_enabled = request.form.get("email_enabled") == "true"
        receiver_email = request.form.get("receiver_email", "").strip()
        threshold = request.form.get("threshold", "70")

        try:
            threshold = float(threshold)

            if threshold < 0 or threshold > 100:
                message = "Threshold must be between 0 and 100."

            elif not receiver_email:
                message = "Please enter a receiver email address."

            else:
                settings = {
                    "email_enabled": email_enabled,
                    "receiver_email": receiver_email,
                    "threshold": threshold
                }

                with open("email_settings.json", "w", encoding="utf-8") as file:
                    json.dump(settings, file, indent=4)

                message = "Email alert settings saved successfully!"

        except ValueError:
            message = "Please enter a valid threshold."

    return render_template(
        "email_settings.html",
        message=message,
        settings=settings
    )


@app.route("/notifications")
def notifications():
    notification_data = {
        "total": 0,
        "unread": 0,
        "high": 0,
        "medium": 0,
        "notifications": []
    }

    history_file = os.path.join("dataset", "prediction_history.csv")
    hash_file = os.path.join("dataset", "report_hashes.json")
    read_file = "notifications_read.json"
    read_ids = set()

    if os.path.exists(read_file):
        try:

            with open(read_file, "r", encoding="utf-8") as file:
                read_ids = set(json.load(file))
        except Exception as e:
            print("Read Notifications Error:", e)


    try:
        if os.path.exists(history_file):
            history_df = pd.read_csv(history_file)

            if not history_df.empty:
                notifications_list = []

                for _, row in history_df.iterrows():

                    fraud_probability = float(
                        row.get("fraud_probability", 0) or 0
                    )

                    # Recalculate risk level consistently
                    if fraud_probability >= 70:
                        risk_level = "HIGH"
                    elif fraud_probability >= 30:
                        risk_level = "MEDIUM"
                    else:
                        risk_level = "LOW"

                    notification = {
                        "prediction_id": row.get("prediction_id", ""),
                        "transaction_type": row.get("transaction_type", ""),
                        "amount": row.get("amount", 0),
                        "fraud_probability": fraud_probability,
                        "risk_level": risk_level,
                        "date_time": row.get("date_time", ""),
                        "is_read": str(row.get("prediction_id", "")) in read_ids
                    }

                    notifications_list.append(notification)

                notification_data["notifications"] = notifications_list
                notification_data["total"] = len(notifications_list)

                notification_data["unread"] = sum(
                    1 for notification in notifications_list
                    if not notification["is_read"]
                )

                notification_data["high"] = sum(
                    1 for notification in notifications_list
                    if notification["risk_level"] == "HIGH"
                )

                notification_data["medium"] = sum(
                    1 for notification in notifications_list
                    if notification["risk_level"] == "MEDIUM"
                )

    except Exception as e:
        print("Notification Center Error:", repr(e))

    return render_template(
        "notifications.html",
        notification_data=notification_data
    )

@app.route("/mark-notification-read/<prediction_id>", methods=["POST"])
def mark_notification_read(prediction_id):
    read_file = "notifications_read.json"
    read_ids = set()

    try:
        if os.path.exists(read_file):
            with open(read_file, "r", encoding="utf-8") as file:
                read_ids = set(json.load(file))

        read_ids.add(prediction_id)

        with open(read_file, "w", encoding="utf-8") as file:
            json.dump(list(read_ids), file, indent=4)

        return redirect("/notifications")

    except Exception as e:
        print("Mark Notification Read Error:", repr(e))
        return redirect("/notifications")

@app.route("/export-notifications")
def export_notifications():

    history_file = os.path.join("dataset", "prediction_history.csv")

    if not os.path.exists(history_file):
        return "Prediction history file not found!"

    try:
        df = pd.read_csv(history_file)

        response = make_response(df.to_csv(index=False))

        response.headers["Content-Disposition"] = (
            "attachment; filename=fraud_notifications_report.csv"
        )

        response.headers["Content-Type"] = "text/csv"

        return response

    except Exception as e:
        print("Export Notifications Error:", repr(e))
        return "Error exporting notifications!"

@app.route("/feature-importance")
def feature_importance():

    importance_file = os.path.join(
        "models",
        "feature_importance.csv"
    )

    if not os.path.exists(importance_file):
        return "Feature importance file not found! Please train the model first."

    try:
        importance_df = pd.read_csv(importance_file)

        importance_data = importance_df.to_dict(orient="records")

        return render_template(
            "feature_importance.html",
            importance_data=importance_data
        )

    except Exception as e:
        print("Feature Importance Error:", repr(e))
        return "Error loading feature importance!"


# --------------------------------------------------
# FRAUD CASE MANAGEMENT
# --------------------------------------------------
@app.route("/fraud_cases")
def fraud_cases():
    cases = load_fraud_cases()

    # Fraud Case Summary Statistics
    total_cases = len(cases)

    pending_cases = sum(
        1 for case in cases.values()
        if case.get("case_status", "Pending") == "Pending"
    )

    under_review_cases = sum(
        1 for case in cases.values()
        if case.get("case_status", "Pending") == "Under Review"
    )

    resolved_cases = sum(
        1 for case in cases.values()
        if case.get("case_status", "Pending") == "Resolved"
    )

    # Total Fraud Amount Analysis
    total_fraud_amount = sum(
        float(case.get("amount", 0) or 0)
        for case in cases.values()
    )

    # Transaction Type Fraud Amount Analysis
    transaction_amounts = {}

    for case in cases.values():
        transaction_type = case.get("transaction_type", "Unknown")
        amount = float(case.get("amount", 0) or 0)

        transaction_amounts[transaction_type] = (
            transaction_amounts.get(transaction_type, 0) + amount
        )

    transaction_types = list(transaction_amounts.keys())
    transaction_amount_values = list(transaction_amounts.values())

    # Risk Level Distribution Analysis
    
    # Risk Level Distribution Analysis
    risk_levels = ["HIGH", "MEDIUM", "LOW"]

    risk_level_counts = {
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0
    }

    for case in cases.values():

        try:
            probability = float(
                case.get("fraud_probability", 0) or 0
            )
        except (ValueError, TypeError):
            probability = 0.0

        # Calculate risk level using fraud probability
        if probability >= 70:
            risk_value = "HIGH"
        elif probability >= 30:
            risk_value = "MEDIUM"
        else:
            risk_value = "LOW"

        risk_level_counts[risk_value] += 1


    # Risk Level Summary Card Values
    high_risk_cases = risk_level_counts["HIGH"]
    medium_risk_cases = risk_level_counts["MEDIUM"]
    low_risk_cases = risk_level_counts["LOW"]

    # NEW: Risk Level Percentage Analysis
    high_risk_percentage = (
        (high_risk_cases / total_cases) * 100
        if total_cases > 0 else 0
    )

    medium_risk_percentage = (
        (medium_risk_cases / total_cases) * 100
        if total_cases > 0 else 0
    )

    low_risk_percentage = (
        (low_risk_cases / total_cases) * 100
        if total_cases > 0 else 0
    )

    risk_level_labels = list(risk_level_counts.keys())
    risk_level_values = list(risk_level_counts.values())

    # Monthly Fraud Trends Analysis
    monthly_stats = {}

    for prediction_id, case in cases.items():

        # Extract date from Prediction ID
        date_text = str(prediction_id)
        transaction_date = None

        try:
            date_part = date_text.split("-")[1]
            transaction_date = datetime.strptime(
                date_part, "%Y%m%d"
            )
        except (ValueError, IndexError):
            pass

        # Fallback: try the case date field
        if transaction_date is None:
            date_text = str(case.get("date", ""))

            for date_format in [
                "%Y-%m-%d",
                "%Y-%m-%d %H:%M:%S",
                "%d-%m-%Y"
            ]:
                try:
                    transaction_date = datetime.strptime(
                        date_text, date_format
                    )
                    break
                except ValueError:
                    continue

        # Skip cases with unavailable dates
        if transaction_date is None:
            continue

        month_key = transaction_date.strftime("%Y-%m")
        month_label = transaction_date.strftime("%b %Y")

        amount = float(case.get("amount", 0) or 0)

        if month_key not in monthly_stats:
            monthly_stats[month_key] = {
                "month": month_label,
                "amount": 0,
                "count": 0
            }

        monthly_stats[month_key]["amount"] += amount
        monthly_stats[month_key]["count"] += 1

    # Sort months chronologically
    sorted_months = sorted(monthly_stats.keys())

    monthly_labels = [
        monthly_stats[month]["month"]
        for month in sorted_months
    ]

    monthly_fraud_amounts = [
        monthly_stats[month]["amount"]
        for month in sorted_months
    ]

    monthly_fraud_counts = [
        monthly_stats[month]["count"]
        for month in sorted_months
    ]

    return render_template(
        "fraud_cases.html",
        cases=cases,
        total_cases=total_cases,
        pending_cases=pending_cases,
        under_review_cases=under_review_cases,
        resolved_cases=resolved_cases,
        total_fraud_amount=total_fraud_amount,
        transaction_types=transaction_types,
        transaction_amount_values=transaction_amount_values,

        # Risk Distribution Chart
        risk_level_labels=risk_level_labels,
        risk_level_values=risk_level_values,

        # Risk Summary Cards
        high_risk_cases=high_risk_cases,
        medium_risk_cases=medium_risk_cases,
        low_risk_cases=low_risk_cases,

        # NEW: Risk Percentage Values
        high_risk_percentage=high_risk_percentage,
        medium_risk_percentage=medium_risk_percentage,
        low_risk_percentage=low_risk_percentage,

        # Monthly Fraud Trends
        monthly_labels=monthly_labels,
        monthly_fraud_amounts=monthly_fraud_amounts,
        monthly_fraud_counts=monthly_fraud_counts
    )



# --------------------------------------------------
# UPDATE FRAUD CASE STATUS
# --------------------------------------------------

@app.route("/update_fraud_case/<prediction_id>", methods=["POST"])
def update_fraud_case(prediction_id):

    cases = load_fraud_cases()

    if prediction_id not in cases:
        return "Fraud case not found.", 404

    new_status = request.form.get("case_status")

    allowed_statuses = [
        "Pending",
        "Under Review",
        "Resolved"
    ]

    if new_status not in allowed_statuses:
        return "Invalid case status.", 400

    cases[prediction_id]["case_status"] = new_status

    save_fraud_cases(cases)

    return redirect(url_for("fraud_cases"))

# --------------------------------------------------
# UPDATE FRAUD CASE INVESTIGATION NOTES
# --------------------------------------------------

@app.route("/update_fraud_notes/<prediction_id>", methods=["POST"])
def update_fraud_notes(prediction_id):

    cases = load_fraud_cases()

    if prediction_id not in cases:
        return "Fraud case not found.", 404

    investigation_notes = request.form.get(
        "investigation_notes", ""
    ).strip()

    cases[prediction_id]["investigation_notes"] = investigation_notes

    save_fraud_cases(cases)

    return redirect(url_for("fraud_cases"))

# --------------------------------------------------
# FRAUD CASE DETAILS
# --------------------------------------------------

@app.route("/fraud_case_details/<prediction_id>")
def fraud_case_details(prediction_id):

    cases = load_fraud_cases()

    if prediction_id not in cases:
        return "Fraud case not found.", 404

    case = cases[prediction_id]

    return render_template(
        "fraud_case_details.html",
        case=case
    )

# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
