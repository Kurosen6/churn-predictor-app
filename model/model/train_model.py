# model/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import os

# ── 1. Create synthetic churn dataset ──────────────────────────────────────
from sklearn.datasets import make_classification
import numpy as np

np.random.seed(42)
X_raw, y = make_classification(
    n_samples=1000, n_features=6, n_informative=4,
    n_redundant=1, random_state=42
)

df = pd.DataFrame(X_raw, columns=[
    "tenure", "monthly_charges", "total_charges",
    "num_products", "support_calls", "satisfaction_score"
])
df["churn"] = y

# ── 2. Split ────────────────────────────────────────────────────────────────
X = df.drop("churn", axis=1)
y = df["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Scale ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 4. Train ────────────────────────────────────────────────────────────────
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# ── 5. Evaluate ─────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))

# ── 6. Save model AND scaler ─────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,  "model/churn_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("✅ Model and scaler saved to /model")