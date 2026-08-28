import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# --------------------------------------------------
# 1. LOAD PROCESSED DATA
# --------------------------------------------------

print("Loading processed data...")

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Data loaded successfully!")


# --------------------------------------------------
# 2. CREATE MODEL
# --------------------------------------------------

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)


# --------------------------------------------------
# 3. TRAIN MODEL
# --------------------------------------------------

print("\nTraining RiskGuard model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 4. MAKE PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 5. EVALUATE MODEL
# --------------------------------------------------

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, digits=4))

roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))


# --------------------------------------------------
# 6. SAVE MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/riskguard_model.pkl")

print("\nModel saved to models/riskguard_model.pkl")