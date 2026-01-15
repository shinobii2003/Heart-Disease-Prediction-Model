import numpy as np
import joblib

# --- Load model, scaler, and feature columns ---
model = joblib.load(r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\heart_disease_model.pkl")
scaler = joblib.load(r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\scaler.pkl")
feature_columns = joblib.load(r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\feature_columns.pkl")

print("✅ Model and scaler loaded successfully.")
print("Expected feature count:", len(feature_columns))

# --- Example Input (must have same feature count) ---
example_input = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])  # sample
print("Input feature count:", example_input.shape[1])

# --- Scale input ---
example_input_scaled = scaler.transform(example_input)

# --- Make prediction ---
prediction = model.predict(example_input_scaled)[0]
print("🔍 Prediction:", "Heart Disease Detected ❤️" if prediction == 1 else "No Heart Disease 💚")

