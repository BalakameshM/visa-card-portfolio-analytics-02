import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib
import requests
import os

# -----------------------------------------------------------
# FIXED PATHS (Docker + Local Friendly)
# -----------------------------------------------------------
# For local: /path/to/project
# For Docker: /app
try:
    ROOT = Path("/app") if Path("/app").exists() else Path(__file__).resolve().parents[1]
except:
    ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

# -----------------------------------------------------------
# STREAMLIT PAGE CONFIG
# -----------------------------------------------------------
st.set_page_config(
    page_title="Visa Pro Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------
# THEME COLORS
# -----------------------------------------------------------
VISA_BLUE = "#1434CB"
VISA_GOLD = "#F7B600"
GREY = "#f5f5f5"

st.markdown(
    f"""
    <style>
        .big-title {{
            font-size: 38px;
            font-weight: 900;
            color: {VISA_BLUE};
            margin-bottom: 10px;
        }}
        .metric-card {{
            padding: 20px;
            border-radius: 15px;
            background-color: white;
            border-left: 6px solid {VISA_BLUE};
            box-shadow: 0 3px 10px rgba(0,0,0,0.08);
        }}
        .sub-title {{
            font-size: 20px;
            color: #444;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------
# HELPERS
# -----------------------------------------------------------
def load_parquet(name):
    path = PROCESSED / name
    if not path.exists():
        st.error(f"❌ File missing: {path}")
        return None
    return pd.read_parquet(path)

def load_model(name):
    path = MODELS / name
    if not path.exists():
        st.error(f"❌ Model missing: {path}")
        return None
    return joblib.load(path)

# -----------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------
st.sidebar.title("📊 Visa Pro Dashboard")
page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview",
        "👥 Customer Segmentation",
        "💳 Card Risk",
        "⚠️ Fraud Detection",
        "📉 Model Monitoring",
        "🔁 Trigger Retraining",
        "🧪 API Tester"
    ]
)

# -----------------------------------------------------------
# PAGE: OVERVIEW
# -----------------------------------------------------------
if page == "🏠 Overview":
    st.markdown("<div class='big-title'>Visa Portfolio Overview</div>", unsafe_allow_html=True)

    cust = load_parquet("customer_features.parquet")
    card = load_parquet("card_features.parquet")
    txn = load_parquet("transaction_fraud_scores.parquet")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Customers", f"{len(cust):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Cards", f"{len(card):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Transactions (sample)", f"{len(txn):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Fraud Rate", f"{txn['fraud_flag'].mean()*100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    fig = px.histogram(
        txn,
        x="amount",
        nbins=60,
        title="Transaction Amount Distribution",
        color_discrete_sequence=[VISA_BLUE],
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------
# PAGE: CUSTOMER SEGMENTATION
# -----------------------------------------------------------
elif page == "👥 Customer Segmentation":
    st.markdown("<div class='big-title'>Customer Segmentation</div>", unsafe_allow_html=True)

    df = load_parquet("customer_features.parquet")
    if df is not None:
        fig = px.scatter(
            df,
            x="cust_avg_spend",
            y="cust_yearly_income",
            color="cluster",
            color_continuous_scale=px.colors.sequential.Blues,
            title="Spend vs Income Segmentation",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.head(50))

# -----------------------------------------------------------
# PAGE: CARD RISK
# -----------------------------------------------------------
elif page == "💳 Card Risk":
    st.markdown("<div class='big-title'>Card Risk Analysis</div>", unsafe_allow_html=True)

    df = load_parquet("card_risk_features.parquet")
    if df is not None:
        fig = px.scatter(
            df,
            x="card_total_spend",
            y="risk_score_model",
            color="risk_label_model",
            title="Card Spend vs Risk Score",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.head(50))

# -----------------------------------------------------------
# PAGE: FRAUD DETECTION
# -----------------------------------------------------------
elif page == "⚠️ Fraud Detection":
    st.markdown("<div class='big-title'>Fraud Detection View</div>", unsafe_allow_html=True)

    df = load_parquet("transaction_fraud_scores.parquet")
    if df is not None:
        fig = px.scatter(
            df,
            x="amount",
            y="anomaly_score",
            color="fraud_flag",
            title="Fraud Score vs Amount",
            color_discrete_sequence=["#2ecc71", "#e74c3c"],
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.head(50))

# -----------------------------------------------------------
# PAGE: MODEL MONITORING
# -----------------------------------------------------------
elif page == "📉 Model Monitoring":
    st.markdown("<div class='big-title'>Model Monitoring & Drift</div>", unsafe_allow_html=True)

    df = load_parquet("transaction_fraud_scores.parquet")
    df["date"] = pd.to_datetime(df["txn_year"].astype(str) + "-" + df["txn_month"].astype(str) + "-01")

    drift = df.groupby("date")["amount"].mean().reset_index()

    fig = px.line(drift, x="date", y="amount", title="Mean Transaction Amount Drift")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------
# PAGE: TRIGGER RETRAINING
# -----------------------------------------------------------
elif page == "🔁 Trigger Retraining":
    st.markdown("<div class='big-title'>Manual Model Retraining</div>", unsafe_allow_html=True)

    if st.button("🔁 Retrain Now"):
        import subprocess
        out = subprocess.run(["python", "run_all.py"], capture_output=True, text=True)
        st.code(out.stdout)

# -----------------------------------------------------------
# PAGE: API TESTER
# -----------------------------------------------------------
elif page == "🧪 API Tester":
    st.markdown("<div class='big-title'>API Tester</div>", unsafe_allow_html=True)
    st.write("Send input to FastAPI model endpoint and view predictions.")

    # Read base URL from env (Docker will set API_BASE_URL=http://visa_api:8000)
    API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

    api_url = st.text_input(
        "API endpoint:",
        f"{API_BASE_URL}/predict/customer"
    )

    payload = st.text_area(
        "Request JSON:",
        '{"cust_avg_spend": 1500, "cust_yearly_income": 50000}'
    )

    if st.button("Send"):
        try:
            res = requests.post(api_url, json=eval(payload))
            st.json(res.json())
        except Exception as e:
            st.error(str(e))