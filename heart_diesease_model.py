import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# --- Load the datasets ---
cleveland = pd.read_csv(r"cleaned_cleveland.csv")
switzerland = pd.read_csv(r"cleaned_switzerland.csv")
hungarian = pd.read_csv(r"cleaned_hungarian.csv")

# --- Combine them ---
combined_df = pd.concat([cleveland, switzerland, hungarian], ignore_index=True)
print("✅ Combined dataset shape:", combined_df.shape)

# --- Clean the dataset safely ---
combined_df.replace("?", pd.NA, inplace=True)  # handle question marks
combined_df = combined_df.apply(pd.to_numeric, errors='coerce')

# Drop rows only if they have too many NaN values
combined_df = combined_df.dropna(thresh=int(0.8 * len(combined_df.columns)))

# Fill remaining NaNs with median (good for numeric features)
combined_df = combined_df.fillna(combined_df.median())

print("✅ Rows after cleaning:", combined_df.shape[0])


# --- Define features and target ---
if 'target' in combined_df.columns:
    y = combined_df['target']
else:
    y = combined_df['num']  # fallback if target column name is 'num'
combined_df['target'] = y.apply(lambda x: 1 if x > 0 else 0)

X = combined_df.drop(['target', 'num'], axis=1, errors='ignore')
y = combined_df['target']

print("Columns used for training:", X.columns.tolist())
print("Total features:", X.shape[1])

# --- Split Train/Test ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Data split complete.")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# --- Feature Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Define Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(kernel='linear', probability=True)
}

# --- Train and Evaluate ---
best_model = None
best_acc = 0

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🔹 Model: {name}")
    print("Accuracy:", round(acc, 2))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    if acc > best_acc:
        best_acc = acc
        best_model = model

# --- Save Best Model and Scaler ---
joblib.dump(best_model, r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\heart_disease_model.pkl")
joblib.dump(scaler, r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\scaler.pkl")
joblib.dump(X.columns.tolist(), r"C:\Users\sahus\OneDrive\Desktop\heart_deisease_prediction\feature_columns.pkl")

print(f"\n✅ Model saved successfully with accuracy {round(best_acc,2)}")
print("✅ Scaler and feature column list saved.")
