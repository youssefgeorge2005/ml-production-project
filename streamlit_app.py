import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
PREDICT_URL = f"{API_URL}/predict"

FEATURES = {
    "mean radius": 17.99,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "worst radius": 25.38,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
}

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🧬")
st.title("Breast Cancer Prediction")
st.write(
    "Enter the 10 selected measurements, then send them to the FastAPI prediction service."
)
st.caption(f"Prediction API: {PREDICT_URL}")

with st.form("prediction_form"):
    st.subheader("Selected input features")
    values = {}
    columns = st.columns(2)
    for index, (feature, sample_value) in enumerate(FEATURES.items()):
        with columns[index % 2]:
            values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=float(sample_value),
                format="%.6f",
            )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    try:
        response = requests.post(PREDICT_URL, json=values, timeout=10)
        if response.status_code == 422:
            st.error(f"The API rejected the input: {response.json().get('detail')}")
        elif response.status_code == 503:
            st.error(
                "The prediction model is unavailable. Train the model and restart the API."
            )
        else:
            response.raise_for_status()
            result = response.json()
            st.success(f"Predicted class: {result['predicted_class']}")
            st.subheader(f"Prediction: {result['predicted_label'].title()}")
    except requests.exceptions.Timeout:
        st.error("The prediction request timed out. Please try again.")
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Check that the API server is running.")
    except requests.exceptions.RequestException as exc:
        st.error(f"Prediction request failed: {exc}")
