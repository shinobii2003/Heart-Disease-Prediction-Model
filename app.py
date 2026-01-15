import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load saved model, scaler, feature order
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

st.title("❤️ Heart Disease Prediction App")
st.write("Fill the patient details below. The model will predict the risk of heart disease.")

st.markdown("---")

# --------------------------
# INPUT FIELDS WITH MEANINGS
# --------------------------

age = st.slider("Age (Years)", 1, 120, 40, help="Age of the person")

sex = st.radio(
    "Sex",
    ("Female", "Male"),
    help="Male = higher risk statistically"
)
sex_val = 1 if sex == "Male" else 0

cp = st.selectbox(
    "Chest Pain Type",
    [
        "Typical Angina",
        "Atypical Angina",
        "Non-anginal Pain",
        "Asymptomatic"
    ],
    help="Type of chest pain experienced"
)
cp_map = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-anginal Pain": 3,
    "Asymptomatic": 4
}
cp_val = cp_map[cp]

trestbps = st.slider(
    "Resting Blood Pressure (mm Hg)",
    80, 200, 120,
    help="Blood pressure at rest"
)

chol = st.slider(
    "Serum Cholesterol (mg/dl)",
    100, 600, 200,
    help="Cholesterol level in blood"
)

fbs = st.radio(
    "Fasting Blood Sugar > 120 mg/dl",
    ("No", "Yes"),
    help="High fasting blood sugar may indicate diabetes risk"
)
fbs_val = 1 if fbs == "Yes" else 0

restecg = st.selectbox(
    "Resting ECG Result",
    ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"],
    help="Electrocardiographic result at rest"
)
restecg_map = {
    "Normal": 0,
    "ST-T Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}
restecg_val = restecg_map[restecg]

thalach = st.slider(
    "Maximum Heart Rate Achieved",
    60, 220, 150,
    help="Higher values usually indicate better cardiovascular fitness"
)

exang = st.radio(
    "Exercise-Induced Angina",
    ("No", "Yes"),
    help="Chest pain during exercise"
)
exang_val = 1 if exang == "Yes" else 0

oldpeak = st.slider(
    "ST Depression (Oldpeak)",
    0.0, 6.5, 1.0,
    help="ST depression induced by exercise relative to rest"
)

slope = st.selectbox(
    "Slope of Peak Exercise ST Segment",
    ["Upsloping (Normal)", "Flat (Neutral)", "Downsloping (Abnormal)"],
    help="Direction of ECG line during exercise"
)
slope_map = {
    "Upsloping (Normal)": 1,
    "Flat (Neutral)": 2,
    "Downsloping (Abnormal)": 3
}
slope_val = slope_map[slope]

ca = st.slider(
    "Number of Major Vessels Colored (0–3)",
    0, 3, 0,
    help="Higher number means more blocked arteries"
)

thal = st.selectbox(
    "Thallium Stress Test Result",
    ["Normal Blood Flow", "Fixed Defect", "Reversible Defect"],
    help="Nuclear imaging test to detect heart perfusion"
)
thal_map = {
    "Normal Blood Flow": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7
}
thal_val = thal_map[thal]

# --------------------------
# PREDICTION
# --------------------------

st.markdown("---")

if st.button("🔍 Predict Heart Disease Risk"):
    
    # Arrange inputs in exact order
    user_input = np.array([
        age, sex_val, cp_val, trestbps, chol, fbs_val,
        restecg_val, thalach, exang_val, oldpeak,
        slope_val, ca, thal_val
    ])

    # Convert to DataFrame to match scaler
    user_df = pd.DataFrame([user_input], columns=feature_columns)

    # Scale input
    scaled_input = scaler.transform(user_df)

    # Predict
    prediction = model.predict(scaled_input)[0]

    # --------------------------
    # OUTPUT RESULT
    # --------------------------
    if prediction == 1:
        st.error("💔 **High Risk of Heart Disease Detected**")
    else:
        st.success("💚 **Low Risk – No Heart Disease Detected**")
