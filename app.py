# app.py - Financial Fraud Detection Web App (Professional & User-Friendly)

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

# Page configuration - professional look
st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="🔒",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 10px;
    }
    .sub-header {
        font-size: 20px;
        color: #4B5563;
        text-align: center;
        margin-bottom: 30px;
    }
    .student-info {
        font-size: 16px;
        color: #6B7280;
        text-align: center;
        margin-bottom: 20px;
    }
    .risk-high {
        background-color: #FEE2E2;
        padding: 15px;
        border-radius: 10px;
        border-left: 6px solid #DC2626;
    }
    .risk-low {
        background-color: #DCFCE7;
        padding: 15px;
        border-radius: 10px;
        border-left: 6px solid #16A34A;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🔒 Credit Card Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Using Advanced Hybrid Machine Learning Models</div>', unsafe_allow_html=True)


st.markdown("---")

# Load model, scaler, and background data
@st.cache_resource
def load_resources():
    model = joblib.load('results/model_LightGBM.pkl')
    scaler = joblib.load('results/scaler.pkl')
    background = joblib.load('results/X_test_scaled.pkl')
    return model, scaler, background

try:
    model, scaler, background = load_resources()
    st.success("✅ Model and data loaded successfully!")
except Exception as e:
    st.error(f"Error loading resources: {e}")
    st.stop()

# Sidebar - Clean and organized input
st.sidebar.header("🧾 Enter Transaction Details")

with st.sidebar:
    st.subheader("Basic Information")
    time = st.slider("Time (seconds since first transaction)", 0, 172792, 95000, help="Time elapsed from the first transaction in the dataset")
    amount = st.number_input("Transaction Amount (€)", min_value=0.0, value=88.00, step=0.01, help="Amount of the transaction in Euros")

    st.subheader("Anonymised PCA Features (V1–V28)")
    st.info("These are transformed features for privacy. Default = 0 (normal). Move sliders to simulate anomalies.")
    
    v_values = []
    cols = st.columns(4)
    for i in range(1, 29):
        with cols[(i-1) % 4]:
            v_values.append(st.slider(f"V{i}", -10.0, 10.0, 0.0, step=0.01, key=f"v{i}"))

# Create input DataFrame
columns = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
input_data = [time, amount] + v_values
input_df = pd.DataFrame([input_data], columns=columns)

# Show input nicely
st.subheader("📋 Your Transaction Input")
st.dataframe(input_df.style.format("{:.4f}").background_gradient(cmap='Blues', axis=1))

# Preprocessing
def preprocess(df):
    df_copy = df.copy()
    scaled = scaler.transform(df_copy[['Time', 'Amount']].values)
    df_copy[['Time', 'Amount']] = scaled
    return df_copy

processed_input = preprocess(input_df)

# Prediction
prediction = model.predict(processed_input)[0]
probability = model.predict_proba(processed_input)[0]

# Results - Professional display
st.subheader("🎯 Fraud Detection Result")

col1, col2 = st.columns([1, 2])

with col1:
    if prediction == 1:
        st.markdown('<div class="risk-high"><strong>🚨 FRAUD DETECTED</strong></div>', unsafe_allow_html=True)
        st.markdown("**Action Recommended:** Block transaction & notify customer")
    else:
        st.markdown('<div class="risk-low"><strong>✅ LEGITIMATE TRANSACTION</strong></div>', unsafe_allow_html=True)
        st.markdown("**Action Recommended:** Approve transaction")

with col2:
    st.metric("Fraud Probability", f"{probability[1]:.2%}")
    st.metric("Model Confidence", f"{max(probability):.2%}")

# SHAP Explanation - Optional & beautiful
st.markdown("---")
st.subheader("🔍 Why Did the Model Decide This? (SHAP Explanation)")

if st.button("Show Detailed Feature Explanation", type="primary"):
    with st.spinner("Generating SHAP explanation..."):
        explainer = shap.TreeExplainer(model, background.sample(100, random_state=42))
        shap_values = explainer.shap_values(processed_input)
        
        if isinstance(shap_values, list):
            sv = shap_values[1]
            base = explainer.expected_value[1]
        else:
            sv = shap_values
            base = explainer.expected_value
        
        fig, ax = plt.subplots(figsize=(12, 8))
        shap.waterfall_plot(
            shap.Explanation(values=sv[0], base_values=base, data=processed_input.iloc[0]),
            max_display=15,
            show=False
        )
        st.pyplot(fig)
        plt.close()
        
        st.info("**Red bars** → increase fraud risk | **Blue bars** → decrease fraud risk")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6B7280;'>
    <strong>Project Highlights:</strong><br>
    • Trained on ULB Credit Card Fraud Dataset (284,807 transactions)<br>
    • Best Model: LightGBM (F1-Score: 0.845 | Recall: 81.08%)<br>
    • Features: SMOTE for imbalance, SHAP for interpretability<br>
    • Fully GDPR-compliant (anonymised PCA features only)
</div>
""", unsafe_allow_html=True)


