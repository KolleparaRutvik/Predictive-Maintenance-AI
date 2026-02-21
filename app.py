# =====================================================
# Predictive Maintenance - FULL FEATURED VERSION
# =====================================================

from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
from datetime import datetime, timedelta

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
    Health Score Logic (0–100%)
    Lower = worse condition
    """
    wear_factor   = min(tool_wear / 250, 1.0)
    torque_factor = min(torque / 80, 1.0)
    rpm_factor    = min(rpm / 3000, 1.0)

    degradation = (wear_factor * 0.5) + (torque_factor * 0.3) + (rpm_factor * 0.2)
    health = max(0, 100 - degradation * 100)
    return round(health, 2)


def get_health_status(health):
    if health >= 75:
        return "Excellent", "health-excellent"
    elif health >= 50:
        return "Good", "health-good"
    elif health >= 25:
        return "Warning", "health-warning"
    else:
        return "Critical", "health-critical"


def estimate_maintenance_days(tool_wear, rpm, torque):
    """
    Estimate days until next maintenance is required
    """
    stress = (tool_wear * 0.5) + (rpm / 50) + (torque * 2)
    days = max(1, int(60 - stress / 5))
    return days


def get_maintenance_urgency(days):
    if days <= 3:
        return "URGENT", "urgency-critical"
    elif days <= 7:
        return "Soon", "urgency-warning"
    elif days <= 14:
        return "Scheduled", "urgency-moderate"
    else:
        return "Normal", "urgency-good"


# =====================================================
# Graph Generation Functions
# =====================================================

def generate_tool_wear_graph(tool_wear):
    """
    Generate tool wear trend graph based on given input value
    Shows simulated historical trend leading to current wear value
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    # Simulate historical wear (last 20 readings leading to current)
    noise = np.random.normal(0, 3, 20)
    base_trend = np.linspace(max(0, tool_wear - 60), tool_wear, 20)
    wear_values = base_trend + noise
    wear_values = np.clip(wear_values, 0, 250)

    time_points = list(range(1, 21))

    # Color gradient based on wear level
    colors = []
    for v in wear_values:
        if v < 100:
            colors.append('#22c55e')
        elif v < 180:
            colors.append('#f59e0b')
        else:
            colors.append('#ef4444')

    # Plot line
    ax.plot(time_points, wear_values, color='#94a3b8', linewidth=1.5, alpha=0.6, zorder=2)
    ax.scatter(time_points, wear_values, c=colors, s=40, zorder=3)

    # Highlight current value
    ax.scatter([20], [wear_values[-1]], color='#f97316', s=120, zorder=4,
               edgecolors='white', linewidths=1.5, label=f'Current: {tool_wear:.0f} min')

    # Threshold lines
    ax.axhline(y=180, color='#f59e0b', linestyle='--', linewidth=1, alpha=0.7, label='Warning (180)')
    ax.axhline(y=210, color='#ef4444', linestyle='--', linewidth=1, alpha=0.7, label='Critical (210)')

    # Fill zones
    ax.axhspan(0, 180, alpha=0.05, color='#22c55e')
    ax.axhspan(180, 210, alpha=0.05, color='#f59e0b')
    ax.axhspan(210, 250, alpha=0.05, color='#ef4444')

    ax.set_title('Tool Wear Trend', color='white', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Readings (Recent)', color='#94a3b8', fontsize=10)
    ax.set_ylabel('Tool Wear (min)', color='#94a3b8', fontsize=10)
    ax.tick_params(colors='#94a3b8')
    ax.spines[:].set_color('#334155')
    ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='white', framealpha=0.8)
    ax.set_ylim(0, 260)

    plt.tight_layout()
    plt.savefig('static/tool_wear_input.png', dpi=120, bbox_inches='tight',
                facecolor='#0f172a')
    plt.close()


def generate_rpm_graph(rpm):
    """
    Generate RPM behaviour graph based on given input value
    Shows simulated RPM fluctuation around the provided value
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    # Simulate RPM fluctuation around given value
    time_points = np.arange(1, 51)
    rpm_values = np.random.normal(rpm, 45, 50)
    rpm_values = np.clip(rpm_values, 500, 3500)

    # Color based on RPM level
    line_color = '#22c55e' if rpm < 2500 else ('#f59e0b' if rpm < 2800 else '#ef4444')

    ax.fill_between(time_points, rpm_values, alpha=0.15, color=line_color)
    ax.plot(time_points, rpm_values, color=line_color, linewidth=1.5, alpha=0.9)
    ax.axhline(y=rpm, color='#60a5fa', linestyle='--', linewidth=1.5, alpha=0.8,
               label=f'Input RPM: {rpm:.0f}')

    # Warning zone
    ax.axhline(y=2800, color='#ef4444', linestyle=':', linewidth=1, alpha=0.7, label='Max Safe (2800)')

    # Shade danger zone
    ax.axhspan(2800, 3500, alpha=0.08, color='#ef4444')

    ax.set_title('RPM Behaviour', color='white', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Time Samples', color='#94a3b8', fontsize=10)
    ax.set_ylabel('Rotational Speed (RPM)', color='#94a3b8', fontsize=10)
    ax.tick_params(colors='#94a3b8')
    ax.spines[:].set_color('#334155')
    ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='white', framealpha=0.8)

    plt.tight_layout()
    plt.savefig('static/rpm_input.png', dpi=120, bbox_inches='tight',
                facecolor='#0f172a')
    plt.close()


def generate_maintenance_timeline(days):
    """
    Generate maintenance countdown timeline visual
    """
    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    total = 60
    elapsed = total - days
    progress = elapsed / total

    # Background bar
    ax.barh(0, total, height=0.5, color='#1e3a5f', edgecolor='none', left=0)

    # Progress bar color
    if days <= 3:
        bar_color = '#ef4444'
    elif days <= 7:
        bar_color = '#f59e0b'
    elif days <= 14:
        bar_color = '#3b82f6'
    else:
        bar_color = '#22c55e'

    ax.barh(0, elapsed, height=0.5, color=bar_color, alpha=0.85, left=0)

    # Milestone markers
    for milestone in [15, 30, 45]:
        ax.axvline(x=milestone, color='#475569', linewidth=1, linestyle='--', alpha=0.6)

    ax.set_xlim(0, total)
    ax.set_ylim(-0.6, 0.6)
    ax.set_title(f'Maintenance Timeline  —  {days} Days Remaining', color='white',
                 fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('Days in Cycle (0–60)', color='#94a3b8', fontsize=9)
    ax.set_yticks([])
    ax.tick_params(colors='#94a3b8')
    ax.spines[:].set_color('#334155')

    # Labels
    ax.text(elapsed / 2, 0, f'{elapsed}d used', ha='center', va='center',
            color='white', fontsize=9, fontweight='bold')
    ax.text(elapsed + (days / 2), 0, f'{days}d left', ha='center', va='center',
            color='#94a3b8', fontsize=9)

    plt.tight_layout()
    plt.savefig('static/maintenance_timeline.png', dpi=120, bbox_inches='tight',
                facecolor='#0f172a')
    plt.close()


def generate_failure_graphs(df):
    """Generate individual failure type distribution graphs"""

    failure_types = {
        "TWF": "Tool Wear Failure",
        "HDF": "Heat Dissipation Failure",
        "PWF": "Power Failure",
        "OSF": "Overstrain Failure",
        "RNF": "Random Failure"
    }

    colors_map = {
        "TWF": "#f97316",
        "HDF": "#ef4444",
        "PWF": "#3b82f6",
        "OSF": "#a855f7",
        "RNF": "#f59e0b"
    }

    for col, title in failure_types.items():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')

        counts = df[col].value_counts().sort_index()
        bars = ax.bar(["Normal", "Failure"] if len(counts) == 2 else counts.index.astype(str),
                      counts.values,
                      color=[colors_map[col], '#ef4444'][:len(counts)],
                      width=0.5, edgecolor='none')

        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    str(val), ha='center', va='bottom', color='white', fontsize=10)

        ax.set_title(title, color='white', fontsize=11, fontweight='bold')
        ax.set_ylabel('Count', color='#94a3b8', fontsize=9)
        ax.tick_params(colors='#94a3b8')
        ax.spines[:].set_color('#334155')
        ax.set_ylim(0, max(counts.values) * 1.15)

        plt.tight_layout()
        plt.savefig(f'static/{col}_failure.png', dpi=110, bbox_inches='tight',
                    facecolor='#0f172a')
        plt.close()


# =====================================================
# Routes
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # --- Get Inputs ---
    air_temp          = float(request.form["air_temp"])
    process_temp      = float(request.form["process_temp"])
    rotational_speed  = float(request.form["rotational_speed"])
    torque            = float(request.form["torque"])
    tool_wear         = float(request.form["tool_wear"])
    machine_type      = request.form["type"]

    type_L = 1 if machine_type == "L" else 0
    type_M = 1 if machine_type == "M" else 0

    features = np.array([[air_temp, process_temp,
                          rotational_speed, torque,
                          tool_wear, type_L, type_M]])

    # --- Prediction ---
    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]
    proba           = model.predict_proba(features_scaled)[0]
    failure_prob    = round(proba[1] * 100, 1)

    # --- Health Score ---
    health_score           = calculate_health(tool_wear, torque, rotational_speed)
    health_label, health_class = get_health_status(health_score)

    # --- Maintenance Days ---
    maintenance_days                    = estimate_maintenance_days(tool_wear, rotational_speed, torque)
    urgency_label, urgency_class        = get_maintenance_urgency(maintenance_days)
    maintenance_date                    = (datetime.now() + timedelta(days=maintenance_days)).strftime("%d %b %Y")

    # --- Alarm System ---
    alarms = []

    if tool_wear > 210:
        alarms.append({"level": "critical", "icon": "🔴", "msg": "Tool Wear CRITICAL — Replace immediately"})
    elif tool_wear > 180:
        alarms.append({"level": "warning", "icon": "🟡", "msg": "Tool Wear High — Monitor closely"})

    if rotational_speed > 2800:
        alarms.append({"level": "critical", "icon": "🔴", "msg": "RPM Exceeds Safe Limit (>2800)"})
    elif rotational_speed > 2500:
        alarms.append({"level": "warning", "icon": "🟡", "msg": "RPM Elevated — Check load"})

    if torque > 70:
        alarms.append({"level": "critical", "icon": "🔴", "msg": "Torque Overload — Risk of overstrain"})
    elif torque > 60:
        alarms.append({"level": "warning", "icon": "🟡", "msg": "Torque High — Near threshold"})

    if process_temp - air_temp > 12:
        alarms.append({"level": "warning", "icon": "🟡", "msg": "Heat Dissipation Risk — Temp delta high"})

    if rotational_speed < 1200:
        alarms.append({"level": "warning", "icon": "🟡", "msg": "Low RPM — Possible power failure risk"})

    if prediction == 1:
        alarms.insert(0, {"level": "critical", "icon": "🚨", "msg": f"MACHINE FAILURE PREDICTED ({failure_prob}% probability)"})

    # --- Failure Risks Detected ---
    risks = []
    if tool_wear > 210:
        risks.append("TWF")
    if process_temp - air_temp > 10:
        risks.append("HDF")
    if torque > 70:
        risks.append("OSF")
    if rotational_speed < 1200:
        risks.append("PWF")

    # --- Generate Graphs ---
    generate_tool_wear_graph(tool_wear)
    generate_rpm_graph(rotational_speed)
    generate_maintenance_timeline(maintenance_days)

    result_text  = "⚠ Machine Failure Likely!" if prediction == 1 else "✅ Machine Operating Normally"
    result_class = "result-failure" if prediction == 1 else "result-normal"

    return render_template(
        "index.html",
        prediction_text   = result_text,
        result_class      = result_class,
        failure_prob      = failure_prob,
        health            = health_score,
        health_label      = health_label,
        health_class      = health_class,
        maintenance_days  = maintenance_days,
        maintenance_date  = maintenance_date,
        urgency_label     = urgency_label,
        urgency_class     = urgency_class,
        alarms            = alarms,
        risks             = risks,
        tool_graph        = "static/tool_wear_input.png",
        rpm_graph         = "static/rpm_input.png",
        timeline_graph    = "static/maintenance_timeline.png",
        # Echo inputs back for display
        inputs = {
            "air_temp": air_temp,
            "process_temp": process_temp,
            "rotational_speed": rotational_speed,
            "torque": torque,
            "tool_wear": tool_wear,
            "type": machine_type
        }
    )


# =====================================================
# Dashboard Route
# =====================================================

@app.route("/dashboard")
def dashboard():

    df = pd.read_csv("ai4i2020.csv")

    generate_failure_graphs(df)

    df_model = df.drop(["UDI", "Product ID"], axis=1)
    df_model = df_model.drop(["TWF","HDF","PWF","OSF","RNF"], axis=1)
    df_model = pd.get_dummies(df_model, columns=["Type"], drop_first=True)

    X = df_model.drop("Machine failure", axis=1)
    y = df_model["Machine failure"]

    X_scaled = scaler.transform(X)
    y_pred   = model.predict(X_scaled)

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    cm = pd.crosstab(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax,
                cmap='Blues', linewidths=0.5,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title('Confusion Matrix', color='white', fontsize=13, fontweight='bold')
    ax.tick_params(colors='#94a3b8')
    ax.set_xlabel('Predicted', color='#94a3b8')
    ax.set_ylabel('Actual', color='#94a3b8')
    plt.tight_layout()
    plt.savefig('static/confusion_matrix.png', dpi=110, bbox_inches='tight', facecolor='#0f172a')
    plt.close()

    # Feature Importance
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    importances = model.feature_importances_
    feat_names  = X.columns.tolist()
    sorted_idx  = np.argsort(importances)
    colors_fi   = ['#ef4444' if importances[i] == max(importances) else '#3b82f6' for i in sorted_idx]
    ax.barh(np.array(feat_names)[sorted_idx], importances[sorted_idx],
            color=colors_fi, edgecolor='none')
    ax.set_title('Feature Importance', color='white', fontsize=13, fontweight='bold')
    ax.tick_params(colors='#94a3b8')
    ax.spines[:].set_color('#334155')
    plt.tight_layout()
    plt.savefig('static/feature_importance.png', dpi=110, bbox_inches='tight', facecolor='#0f172a')
    plt.close()

    # Failure Distribution
    fig, ax = plt.subplots(figsize=(5, 3.5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    counts = df["Machine failure"].value_counts().sort_index()
    ax.bar(["Normal", "Failure"], counts.values,
           color=['#22c55e', '#ef4444'], width=0.5)
    for i, (bar, val) in enumerate(zip(ax.patches, counts.values)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(val), ha='center', color='white', fontsize=12, fontweight='bold')
    ax.set_title('Failure Distribution', color='white', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count', color='#94a3b8')
    ax.tick_params(colors='#94a3b8')
    ax.spines[:].set_color('#334155')
    plt.tight_layout()
    plt.savefig('static/failure_distribution.png', dpi=110, bbox_inches='tight', facecolor='#0f172a')
    plt.close()

    # Stats
    total     = len(df)
    failures  = int(df["Machine failure"].sum())
    fail_rate = round(failures / total * 100, 2)

    return render_template("dashboard.html",
                           total=total,
                           failures=failures,
                           fail_rate=fail_rate)


# =====================================================
# Run App
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)