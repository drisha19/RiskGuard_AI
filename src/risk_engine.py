import pandas as pd
import joblib


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("models/riskguard_model.pkl")


# --------------------------------------------------
# RISK CLASSIFICATION
# --------------------------------------------------

def calculate_risk(probability):

    risk_score = round(probability * 100, 2)

    if risk_score < 30:
        risk_level = "LOW"
        decision = "APPROVE"

    elif risk_score < 70:
        risk_level = "MEDIUM"
        decision = "MANUAL REVIEW"

    else:
        risk_level = "HIGH"
        decision = "FLAG FOR REVIEW"

    return risk_score, risk_level, decision


# --------------------------------------------------
# GENERATE SIMPLE EXPLANATION
# --------------------------------------------------

def generate_explanation(probability, risk_level):

    if risk_level == "LOW":
        return (
            "The transaction pattern is similar to legitimate "
            "transactions observed by the model."
        )

    elif risk_level == "MEDIUM":
        return (
            "The transaction contains unusual patterns. "
            "Additional verification is recommended."
        )

    else:
        return (
            "The transaction shows patterns strongly associated "
            "with fraudulent activity and should be reviewed."
        )


# --------------------------------------------------
# TEST WITH TRANSACTIONS
# --------------------------------------------------

if __name__ == "__main__":

    print("Loading test transactions...")

    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

    # Find one genuine transaction
    genuine_index = y_test[y_test == 0].index[0]

    # Find one actual fraudulent transaction
    fraud_index = y_test[y_test == 1].index[0]

    test_cases = {
        "GENUINE TRANSACTION": genuine_index,
        "FRAUD TRANSACTION": fraud_index
    }

    for transaction_type, index in test_cases.items():

        transaction = X_test.iloc[[index]]

        probability = model.predict_proba(transaction)[0][1]

        risk_score, risk_level, decision = calculate_risk(
            probability
        )

        explanation = generate_explanation(
            probability,
            risk_level
        )

        print("\n" + "=" * 50)
        print(transaction_type)
        print("=" * 50)

        print(f"Fraud Probability : {probability:.4f}")
        print(f"Risk Score        : {risk_score}/100")
        print(f"Risk Level        : {risk_level}")
        print(f"Decision          : {decision}")
        print(f"Explanation       : {explanation}")