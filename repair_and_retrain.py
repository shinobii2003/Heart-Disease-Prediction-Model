# repair_and_retrain.py
import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------
# CONFIG: update paths if needed
# -------------------------
PROJECT_DIR = Path(r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction")
os.chdir(PROJECT_DIR)

CLE_PATH = "cleaned_cleveland.csv"
SWI_PATH = "cleaned_switzerland.csv"
HUN_PATH = "cleaned_hungarian.csv"

SAVE_MODEL = PROJECT_DIR / "heart_disease_model.pkl"
SAVE_SCALER = PROJECT_DIR / "scaler.pkl"
SAVE_FEATURES = PROJECT_DIR / "feature_columns.pkl"

# healthy sample (based on feature order you provided)
# ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
healthy_sample = np.array([[35, 0, 2, 120, 200, 0, 0, 160, 0, 0.0, 0, 0, 0]])  # female, non-anginal, normal everything

def load_data():
    # Load cleaned CSVs (they must exist)
    dfs = []
    for p in [CLE_PATH, SWI_PATH, HUN_PATH]:
        if Path(p).exists():
            dfs.append(pd.read_csv(p))
        else:
            print(f"Warning: {p} not found. Skipping.")
    if not dfs:
        raise FileNotFoundError("No cleaned CSV files found in project folder.")
    combined = pd.concat(dfs, ignore_index=True)
    return combined

def preprocess_df(df):
    # Replace placeholders and coerce numeric
    df = df.replace("?", pd.NA)
    df = df.apply(pd.to_numeric, errors="coerce")
    # Try to find target column
    if "target" in df.columns:
        target_col = "target"
    elif "num" in df.columns:
        target_col = "num"
    else:
        # assume last column
        target_col = df.columns[-1]
        print(f"No explicit 'target' or 'num' column found. Using last column '{target_col}' as target.")
    # Convert to binary: 0 -> 0, 1-4 -> 1
    df[target_col] = df[target_col].apply(lambda x: 1 if (pd.notna(x) and x > 0) else 0)
    # Drop rows that are mostly empty but keep those with enough info
    df = df.dropna(thresh=int(0.6 * len(df.columns)))
    # Fill remaining NaNs with median
    df = df.fillna(df.median(numeric_only=True))
    return df, target_col

def diagnose_and_train():
    df = load_data()
    print("Loaded combined dataset shape:", df.shape)

    df, target_col = preprocess_df(df)
    print("After preprocess shape:", df.shape)
    print("Using target column:", target_col)

    # ensure features are the ones in your feature list
    feature_columns = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
    # Check columns presence
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        print("ERROR: these expected feature columns are missing from combined DF:", missing)
        print("Current columns:", df.columns.tolist())
        return

    X = df[feature_columns]
    y = df[target_col].astype(int)

    # show class balance
    counts = y.value_counts().to_dict()
    print("Class distribution (0=no disease, 1=disease):", counts)

    # if class imbalance extremely skewed, show warning
    total = len(y)
    if counts.get(1,0) / total > 0.9:
        print("Warning: dataset is heavily skewed towards 'disease' class. Model may be biased.")

    # split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Train RandomForest (stable)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    print(f"Retrained RandomForest accuracy: {acc:.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred))

    # Save model, scaler, features
    joblib.dump(clf, SAVE_MODEL)
    joblib.dump(scaler, SAVE_SCALER)
    joblib.dump(feature_columns, SAVE_FEATURES)
    print("Saved new model, scaler, and feature list to project folder.")

    # Quick test: test healthy sample
    hs_scaled = scaler.transform(healthy_sample)
    pred = clf.predict(hs_scaled)[0]
    print("Healthy sample prediction (0=No disease, 1=Disease):", pred)
    return clf, scaler, feature_columns

def test_existing_model():
    # If model exists, test it with healthy sample to see behavior
    if not SAVE_MODEL.exists() or not SAVE_SCALER.exists() or not SAVE_FEATURES.exists():
        print("No existing saved model/scaler/features found.")
        return False
    model = joblib.load(SAVE_MODEL)
    scaler = joblib.load(SAVE_SCALER)
    cols = joblib.load(SAVE_FEATURES)
    print("Loaded existing model, scaler and feature list.")
    print("Feature list (loaded):", cols)
    # check length match
    if healthy_sample.shape[1] != len(cols):
        print("Healthy sample length", healthy_sample.shape[1], "does not match feature count", len(cols))
        return False
    # scale and predict
    try:
        hs_scaled = scaler.transform(healthy_sample)
        pred = model.predict(hs_scaled)[0]
        print("Existing model healthy-sample prediction:", pred)
        return pred == 0  # good if 0
    except Exception as e:
        print("Error when testing existing model:", e)
        return False

if __name__ == "__main__":
    print("STEP A: test existing saved model (if present) with healthy sample.")
    ok = test_existing_model()
    if ok:
        print("Existing model predicts healthy sample as NO DISEASE (good). No retrain needed.")
    else:
        print("\nSTEP B: retraining model from cleaned CSVs to fix labeling/order issues.")
        clf, scaler, feature_columns = diagnose_and_train()
        # final check
        hs_scaled = scaler.transform(healthy_sample)
        final_pred = clf.predict(hs_scaled)[0]
        print("After retrain, healthy sample prediction:", final_pred)
        if final_pred == 0:
            print("SUCCESS: healthy sample now predicts NO DISEASE.")
        else:
            print("Note: healthy sample still predicted DISEASE. Consider checking your cleaned CSV content / class balance.")
