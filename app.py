from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models"/"best_model.joblib"
st.set_page_config(page_title="Churn Retention Intelligence",layout="wide")
st.title("Customer Churn & Retention Intelligence")
if not MODEL.exists():
    st.warning("Train the model first: python download_data.py && python train.py"); st.stop()
bundle=joblib.load(MODEL); pipe=bundle["pipeline"]; threshold=bundle["threshold"]
st.caption(f"Validation-selected probability threshold: {threshold:.3f}")
st.write("Enter a sample customer profile. This demo scores the IBM fictional telecom sample schema.")
features=bundle["features"]; vals={}
for col in features:
    if col in ["tenure"]: vals[col]=st.number_input(col,0,72,12)
    elif col in ["MonthlyCharges","TotalCharges"]: vals[col]=st.number_input(col,0.0,10000.0,70.0)
    elif col=="SeniorCitizen": vals[col]=st.selectbox(col,[0,1])
    elif col=="gender": vals[col]=st.selectbox(col,["Female","Male"])
    elif col=="Partner": vals[col]=st.selectbox(col,["Yes","No"])
    elif col=="Dependents": vals[col]=st.selectbox(col,["Yes","No"])
    elif col=="PhoneService": vals[col]=st.selectbox(col,["Yes","No"])
    elif col=="MultipleLines": vals[col]=st.selectbox(col,["No","Yes","No phone service"])
    elif col=="InternetService": vals[col]=st.selectbox(col,["DSL","Fiber optic","No"])
    elif col=="OnlineSecurity": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="OnlineBackup": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="DeviceProtection": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="TechSupport": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="StreamingTV": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="StreamingMovies": vals[col]=st.selectbox(col,["Yes","No","No internet service"])
    elif col=="Contract": vals[col]=st.selectbox(col,["Month-to-month","One year","Two year"])
    elif col=="PaperlessBilling": vals[col]=st.selectbox(col,["Yes","No"])
    elif col=="PaymentMethod": vals[col]=st.selectbox(col,["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
    else: vals[col]=st.text_input(col,"No")
if st.button("Estimate churn risk"):
    row=pd.DataFrame([vals],columns=features); probability=float(pipe.predict_proba(row)[0,1])
    st.metric("Estimated churn probability",f"{probability:.1%}")
    st.write("Above validation threshold: **Prioritise for human-reviewed retention outreach**" if probability>=threshold else "Below validation threshold: **Monitor; do not assume zero risk**")
    st.caption("A model score is not a causal explanation or a guaranteed prediction.")
