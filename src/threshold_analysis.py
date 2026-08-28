import pandas as pd
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading test data...")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

model = joblib.load("models/riskguard_model.pkl")


# --------------------------------------------------
# GET FRAUD PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# TEST DIFFERENT THRESHOLDS
# --------------------------------------------------

thresholds = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    0.98,
    0.99
]


print("\nTHRESHOLD ANALYSIS")
print("=" * 70)

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions
    ).ravel()

    print(f"\nThreshold: {threshold}")

    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print(f"TP        : {tp}")
    print(f"FP        : {fp}")
    print(f"FN        : {fn}")
    print(f"TN        : {tn}")