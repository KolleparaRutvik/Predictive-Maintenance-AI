# =====================================================
# Predictive Maintenance Flask Application (UPGRADED)
# =====================================================

from flask import Flask, render_template, request
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

app = Flask(__name__)

# =====================================================
# Load Model & Scaler
# =====================================================

model = joblib.load("predictive_maintenance_model.pkl")
scaler = joblib.load("scaler.pkl")


# =====================================================
# Utility Functions
# =====================================================

def calculate_health(tool_wear, torque, rpm):
    """
    Simple Health Score Logic (0–100%)
    """
    wear_factor = tool_wear / 250
    torque_factor = torque / 80
    rpm_factor = rpm / 3000

    degradation = (wear_factor + torque_factor + rpm_factor) / 3
    health = max(0, 100 - degradation * 100)

    return round(health, 2)


def estimate_maintenance_days(tool_wear, rpm, torque):
    """
    Estimate remaining maintenance days
    """
    stress = (tool_wear * 0.5) + (rpm / 50) + (torque * 2)

    remaining_life = max(1, int(60 - stress / 5))
    return remaining_life


def generate_input_graphs(tool_wear, rpm):

    # Tool Wear Graph
    plt.figure()
    wear_progress = np.linspace(tool_wear - 40, tool_wear + 10, 10)
    plt.plot(wear_progress)
    plt.title("Tool Wear Trend")
    plt.xlabel("Time")
    plt.ylabel("Tool Wear")
    plt.savefig("static/tool_wear_input.png")
    plt.close()

    # RPM Graph
    plt.figure()
    rpm_values = np.random.normal(rpm, 50, 20)
    plt.plot(rpm_values)
    plt.title("RPM Behaviour")
    plt.xlabel("Time")
    plt.ylabel("Rotational Speed")
    plt.savefig("static/rpm_input.png")
    plt.close()


# =====================================================
# Routes
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # ===============================
    # Get Inputs
    # ===============================
    air_temp = float(request.form["air_temp"])
    process_temp = float(request.form["process_temp"])
    rotational_speed = float(request.form["rotational_speed"])
    torque = float(request.form["torque"])
    tool_wear = float(request.form["tool_wear"])
    machine_type = request.form["type"]

    type_L = 1 if machine_type == "L" else 0
    type_M = 1 if machine_type == "M" else 0

    features = np.array([[air_temp, process_temp,
                          rotational_speed, torque,
                          tool_wear, type_L, type_M]])

    # ===============================
    # Prediction
    # ===============================
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    # ===============================
    # Health & Maintenance Logic
    # ===============================
    health_score = calculate_health(
        tool_wear, torque, rotational_speed)

    maintenance_days = estimate_maintenance_days(
        tool_wear, rotational_speed, torque)

    # ===============================
    # Alarm System
    # ===============================
    alerts = []

    if tool_wear > 200:
        alerts.append("⚠ Tool Wear Critical")

    if rotational_speed > 2800:
        alerts.append("⚠ RPM Too High")

    if torque > 65:
        alerts.append("⚠ Torque Overload")

    if prediction == 1:
        alerts.append("🚨 FAILURE LIKELY!")

    alert_message = " | ".join(alerts) if alerts else "✅ Machine Stable"

    # ===============================
    # Generate Graphs
    # ===============================
    generate_input_graphs(tool_wear, rotational_speed)

    # ===============================
    # Result Text
    # ===============================
    if prediction == 1:
        result = "⚠ Machine Failure Likely!"
    else:
        result = "✅ Machine Operating Normally"

    return render_template(
        "index.html",
        prediction_text=result,
        health=health_score,
        maintenance_days=maintenance_days,
        alerts=alert_message,
        tool_graph="static/tool_wear_input.png",
        rpm_graph="static/rpm_input.png"
    )


# =====================================================
# Dashboard
# =====================================================

@app.route("/dashboard")
def dashboard():

    df = pd.read_csv("ai4i2020.csv")

    # Drop only unnecessary columns
    df = df.drop(["UDI", "Product ID"], axis=1)

    # Create failure graphs
    generate_failure_graphs(df)

    # ML preprocessing (same as training)
    df_model = df.drop(["TWF","HDF","PWF","OSF","RNF"], axis=1)
    df_model = pd.get_dummies(df_model, columns=["Type"], drop_first=True)

    X = df_model.drop("Machine failure", axis=1)
    y = df_model["Machine failure"]

    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    # Confusion Matrix
    plt.figure()
    sns.heatmap(pd.crosstab(y, y_pred), annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.savefig("static/confusion_matrix.png")
    plt.close()

    return render_template("dashboard.html")
# =====================================================
# Failure Graph Generator
# =====================================================

def generate_failure_graphs(df):

    failure_types = {
        "TWF": "Tool Wear Failure",
        "HDF": "Heat Dissipation Failure",
        "PWF": "Power Failure",
        "OSF": "Overstrain Failure",
        "RNF": "Random Failure"
    }

    for col, title in failure_types.items():

        plt.figure()
        df[col].value_counts().plot(kind="bar")
        plt.title(title)
        plt.xlabel("Failure (0 = No, 1 = Yes)")
        plt.ylabel("Count")

        plt.tight_layout()
        plt.savefig(f"static/{col}_failure.png")
        plt.close()


# =====================================================
# Run App
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)