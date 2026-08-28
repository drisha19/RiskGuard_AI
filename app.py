import streamlit as st
import pandas as pd
import joblib

from src.risk_engine import calculate_risk, generate_explanation


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="RiskGuard AI",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("models/riskguard_model.pkl")


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🛡️ RiskGuard AI")

st.subheader(
    "AI-Powered Payment Fraud & Risk Detection System"
)

st.write(
    "Analyze payment transactions and generate an AI-based "
    "fraud probability, risk score, and recommended action."
)


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

X_test = pd.read_csv(
    "data/processed/X_test.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Transaction Selection")

option = st.sidebar.selectbox(
    "Select transaction type",
    [
        "Random Transaction",
        "Known Genuine Transaction",
        "Known Fraud Transaction"
    ]
)


# --------------------------------------------------
# SELECT TRANSACTION
# --------------------------------------------------

if option == "Known Genuine Transaction":

    index = y_test[
        y_test == 0
    ].sample(1).index[0]

elif option == "Known Fraud Transaction":

    index = y_test[
        y_test == 1
    ].sample(1).index[0]

else:

    index = X_test.sample(1).index[0]


transaction = X_test.iloc[[index]]

actual_class = y_test.iloc[index]


# --------------------------------------------------
# SHOW TRANSACTION
# --------------------------------------------------

st.subheader("Transaction Details")

st.dataframe(
    transaction,
    use_container_width=True
)


# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------

if st.button("🔍 Analyze Transaction"):

    # ----------------------------------------------
    # MODEL PREDICTION
    # ----------------------------------------------

    probability = model.predict_proba(
        transaction
    )[0][1]

    risk_score, risk_level, decision = calculate_risk(
        probability
    )

    explanation = generate_explanation(
        probability,
        risk_level
    )


    # ----------------------------------------------
    # RISK ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader("Risk Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Risk Score",
            f"{risk_score}/100"
        )

    with col3:

        st.metric(
            "Risk Level",
            risk_level
        )


    # ----------------------------------------------
    # RECOMMENDED ACTION
    # ----------------------------------------------

    st.subheader("Recommended Action")

    if risk_level == "LOW":

        st.success(
            f"✅ {decision}"
        )

    elif risk_level == "MEDIUM":

        st.warning(
            f"⚠️ {decision}"
        )

    else:

        st.error(
            f"🚨 {decision}"
        )


    # ----------------------------------------------
    # AI EXPLANATION
    # ----------------------------------------------

    st.subheader("AI Risk Explanation")

    st.info(
        explanation
    )


    # ----------------------------------------------
    # TRANSACTION INVESTIGATION PANEL
    # ----------------------------------------------

    st.subheader(
        "🕵️ Transaction Investigation"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**Risk Score:** {risk_score}/100"
        )

    with col2:

        st.write(
            f"**Risk Level:** {risk_level}"
        )


    if risk_level == "HIGH":

        st.error(
            "🚨 High-risk transaction detected"
        )

        st.write(
            "### Recommended Controls"
        )

        st.write(
            "✅ Hold transaction for review"
        )

        st.write(
            "✅ Request additional verification"
        )

        st.write(
            "✅ Escalate to fraud investigation"
        )

        st.write(
            "### Model Decision"
        )

        st.write(
            "The transaction exhibits patterns strongly "
            "associated with fraudulent activity."
        )


    elif risk_level == "MEDIUM":

        st.warning(
            "⚠️ Suspicious transaction"
        )

        st.write(
            "### Recommended Controls"
        )

        st.write(
            "✅ Request additional verification"
        )

        st.write(
            "✅ Perform manual review"
        )

        st.write(
            "✅ Monitor subsequent transactions"
        )

        st.write(
            "### Model Decision"
        )

        st.write(
            "The transaction contains unusual patterns "
            "and requires additional verification "
            "before approval."
        )


    else:

        st.success(
            "✅ Low-risk transaction"
        )

        st.write(
            "### Recommended Controls"
        )

        st.write(
            "✅ Approve transaction"
        )

        st.write(
            "✅ Continue standard monitoring"
        )

        st.write(
            "### Model Decision"
        )

        st.write(
            "The transaction is consistent with "
            "patterns observed in legitimate transactions."
        )


    # ----------------------------------------------
    # DATASET GROUND TRUTH
    # ----------------------------------------------

    st.subheader(
        "Dataset Ground Truth"
    )

    if actual_class == 1:

        st.write(
            "Actual Transaction: **FRAUD**"
        )

    else:

        st.write(
            "Actual Transaction: **GENUINE**"
        )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.header(
    "📊 Model Performance"
)

st.write(
    "RiskGuard AI uses an operational fraud threshold "
    "of 0.98 to reduce false alarms while preserving "
    "strong fraud detection."
)


col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Fraud Precision",
        "51.52%"
    )

with col2:

    st.metric(
        "Fraud Recall",
        "86.73%"
    )

with col3:

    st.metric(
        "F1 Score",
        "64.64%"
    )


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

st.subheader(
    "Operational Confusion Matrix"
)

confusion_data = pd.DataFrame(
    [
        [56784, 80],
        [13, 85]
    ],
    columns=[
        "Predicted Genuine",
        "Predicted Fraud"
    ],
    index=[
        "Actual Genuine",
        "Actual Fraud"
    ]
)

st.dataframe(
    confusion_data,
    use_container_width=True
)


# --------------------------------------------------
# PERFORMANCE EXPLANATION
# --------------------------------------------------

st.info(
    "At the selected 0.98 threshold, RiskGuard detects "
    "85 of 98 fraudulent transactions while reducing "
    "false positives from 1,386 to 80."
)

st.caption(
    "Model ranking performance: "
    "ROC-AUC = 97.22% | PR-AUC = 71.59%"
)