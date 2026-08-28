# 🛡️ RiskGuard AI

## AI-Powered Payment Fraud & Risk Detection System

RiskGuard AI is an intelligent payment risk management prototype designed to identify potentially fraudulent transactions using machine learning.

Instead of providing only a binary fraud prediction, RiskGuard converts the model's fraud probability into an interpretable risk score and provides a recommended action for transaction review.

---

## 🎯 Track

**AI Risk Manager**

RiskGuard AI is designed for the AI Risk Manager track by providing automated transaction risk assessment, fraud detection, risk scoring, and investigation recommendations.

---

## ❗ Problem Statement

Digital payment systems process large volumes of transactions, making manual fraud detection difficult and inefficient.

Fraud detection systems must also deal with highly imbalanced data, where fraudulent transactions represent only a very small percentage of total transactions.

A model that simply maximizes accuracy may fail to identify fraudulent transactions effectively.

RiskGuard AI addresses this problem by combining machine-learning-based fraud detection with risk scoring, threshold optimization, and actionable transaction investigation recommendations.

---

## 💡 Proposed Solution

RiskGuard AI analyzes transaction features using a trained machine learning model.

The system generates:

- Fraud probability
- Risk score from 0–100
- LOW, MEDIUM, or HIGH risk classification
- Recommended transaction action
- Human-readable risk explanation
- Investigation recommendations

The application is delivered through an interactive Streamlit dashboard.

---

## ⚙️ System Workflow

```text
Payment Transaction
        ↓
Data Preprocessing
        ↓
Feature Scaling
        ↓
Machine Learning Model
        ↓
Fraud Probability
        ↓
Risk Scoring Engine
        ↓
LOW / MEDIUM / HIGH Risk
        ↓
Recommended Action
        ↓
Risk Explanation
        ↓
Transaction Investigation
```

---

## 🧠 Machine Learning Model

The current RiskGuard prototype uses:

**Logistic Regression with class-weight balancing**

Class weighting is used because the fraud dataset is highly imbalanced.

The model generates a probability representing the likelihood that a transaction belongs to the fraudulent class.

---

## 📊 Dataset

The project uses the Credit Card Fraud Detection dataset obtained through OpenML.

Dataset characteristics:

- Total transactions: **284,807**
- Genuine transactions: **284,315**
- Fraudulent transactions: **492**
- Features: **30 transaction features**
- Target variable: **Class**
- `0` = Genuine
- `1` = Fraud

The `V1–V28` attributes are anonymized PCA-transformed features.

`Time` and `Amount` are also included as transaction features.

---

## 🧹 Data Preprocessing

The preprocessing pipeline includes:

1. Dataset loading
2. Missing-value verification
3. Target conversion
4. Feature/target separation
5. Stratified 80/20 train-test split
6. Standardization of `Time` and `Amount`
7. Saving processed datasets and preprocessing objects

Final split:

- Training transactions: **227,845**
- Testing transactions: **56,962**
- Training fraud cases: **394**
- Testing fraud cases: **98**

---

## ⚖️ Handling Class Imbalance

Fraud represents only a very small proportion of the dataset.

Therefore, the Logistic Regression model uses:

```python
class_weight="balanced"
```

This increases the importance of minority fraud samples during training.

---

## 🎚️ Risk Threshold Optimization

Using the default probability threshold of `0.50`, the model achieved high fraud recall but generated many false-positive alerts.

RiskGuard therefore evaluates different decision thresholds.

### Default threshold — 0.50

- True Positives: **90**
- False Positives: **1,386**
- False Negatives: **8**
- Fraud Recall: **91.84%**
- Fraud Precision: **6.10%**

### Operational high-risk threshold — 0.98

- True Positives: **85**
- False Positives: **80**
- False Negatives: **13**
- True Negatives: **56,784**
- Fraud Precision: **51.52%**
- Fraud Recall: **86.73%**
- F1 Score: **64.64%**

This threshold reduces false-positive alerts from **1,386 to 80**, approximately a **94.2% reduction**, while detecting **85 of the 98 fraudulent transactions** in the held-out test set.

The `0.98` threshold is an operational design choice intended to reduce unnecessary transaction reviews while retaining strong fraud detection.

---

## 🚦 Risk Decision Engine

RiskGuard converts fraud probability into a risk score:

```text
Risk Score = Fraud Probability × 100
```

The prototype uses the following operational policy:

| Fraud Probability | Risk Level | Recommended Action |
|---|---|---|
| < 0.80 | LOW | APPROVE |
| 0.80 – < 0.98 | MEDIUM | MANUAL REVIEW |
| ≥ 0.98 | HIGH | FLAG FOR REVIEW |

These thresholds are prototype decision policies and should not be interpreted as production banking rules.

---

## 📈 Model Performance

RiskGuard's ranking performance on the held-out test set:

| Metric | Result |
|---|---:|
| ROC-AUC | **97.22%** |
| PR-AUC | **71.59%** |

Operational performance at the selected `0.98` high-risk threshold:

| Metric | Result |
|---|---:|
| Fraud Precision | **51.52%** |
| Fraud Recall | **86.73%** |
| F1 Score | **64.64%** |
| True Positives | **85** |
| False Positives | **80** |
| False Negatives | **13** |
| True Negatives | **56,784** |

---

## 🕵️ Transaction Investigation

For every analyzed transaction, RiskGuard provides a recommended response.

### HIGH Risk

- Hold transaction for review
- Request additional verification
- Escalate to fraud investigation

### MEDIUM Risk

- Request additional verification
- Perform manual review
- Monitor subsequent transactions

### LOW Risk

- Approve transaction
- Continue standard monitoring

---

## 🖥️ Dashboard

The Streamlit application allows users to analyze:

- Random transactions
- Known genuine test transactions
- Known fraudulent test transactions

For each transaction, the dashboard displays:

- Fraud probability
- Risk score
- Risk level
- Recommended action
- Risk explanation
- Investigation controls
- Dataset ground truth
- Model performance

---

## 🛠️ Technology Stack

- Python
- Pandas
- Scikit-learn
- OpenML
- Joblib
- Streamlit

---

## 📁 Project Structure

```text
RiskGuard_AI/
│
├── data/
│   ├── creditcard.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│   ├── scaler.pkl
│   └── riskguard_model.pkl
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── risk_engine.py
│   └── threshold_analysis.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Create virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run preprocessing

```bash
python src/preprocessing.py
```

### 5. Train the model

```bash
python src/train_model.py
```

### 6. Run threshold analysis

```bash
python src/threshold_analysis.py
```

### 7. Launch RiskGuard AI

```bash
streamlit run app.py
```

The dashboard will then be available through the local Streamlit server.

---

## ⚠️ Limitations

RiskGuard AI is a prototype built using an anonymized historical fraud dataset.

The current system:

- Does not process live payment traffic
- Does not connect to a real payment gateway
- Uses anonymized PCA features
- Uses a prototype risk policy rather than production risk rules
- Does not model user/device history
- Has not been validated for production financial decision-making

---

## 🔮 Future Improvements

Future versions could include:

- Real-time transaction streaming
- Device and behavioral risk signals
- Merchant-level risk features
- Explainable AI techniques
- Model monitoring and drift detection
- Adaptive risk thresholds
- Human analyst feedback loops
- More advanced fraud-detection models

---

## 🏁 Conclusion

RiskGuard AI demonstrates how machine learning can support payment risk management by combining fraud prediction with operational risk scoring and investigation recommendations.

The prototype prioritizes both fraud detection and false-positive reduction, providing a practical decision-support workflow rather than only a binary machine-learning prediction.

---

## Disclaimer

RiskGuard AI is an educational prototype and is not intended for production financial decision-making.