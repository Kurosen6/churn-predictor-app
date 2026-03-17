import streamlit as st
import requests

st.set_page_config(page_title="Churn Predictor", page_icon="??", layout="centered")

st.title("?? Customer Churn Predictor")
st.markdown("Fill in the customer details below to predict whether they will churn.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0.0, value=12.0)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=65.5)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=786.0)
    with col2:
        num_products = st.number_input("Number of Products", min_value=0.0, value=2.0)
        support_calls = st.number_input("Support Calls", min_value=0.0, value=1.0)
        satisfaction_score = st.number_input("Satisfaction Score (1-5)", min_value=1.0, max_value=5.0, value=3.5)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    payload = {
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_products": num_products,
        "support_calls": support_calls,
        "satisfaction_score": satisfaction_score
    }
    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        result = response.json()

        st.divider()
        if result["churn_label"] == "Yes":
            st.error(f"?? This customer is likely to CHURN")
        else:
            st.success(f"? This customer is likely to STAY")

        col1, col2 = st.columns(2)
        col1.metric("Prediction", result["churn_label"])
        col2.metric("Churn Probability", f"{result['churn_probability'] * 100:.1f}%")

    except Exception as e:
        st.error(f"Error connecting to API: {e}")
