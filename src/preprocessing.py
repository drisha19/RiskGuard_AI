import os
import pandas as pd
import openml
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. LOAD OR DOWNLOAD DATASET
# --------------------------------------------------

DATA_PATH = "data/creditcard.csv"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

if not os.path.exists(DATA_PATH):

    print("Dataset not found locally.")
    print("Downloading Credit Card Fraud dataset from OpenML...")

    dataset = openml.datasets.get_dataset(42397)

    X, y, _, _ = dataset.get_data(
        target=dataset.default_target_attribute
    )

    df = X.copy()

    # Convert boolean target to integer:
    # False -> 0
    # True  -> 1
    df["Class"] = y.astype(int)

    df.to_csv(
        DATA_PATH,
        index=False
    )

    print("Dataset downloaded successfully!")
    print("Dataset saved to:", DATA_PATH)

else:

    print("Loading local dataset...")

    df = pd.read_csv(DATA_PATH)


print("\nDataset loaded successfully!")
print("Original shape:", df.shape)


# --------------------------------------------------
# 2. CHECK MISSING VALUES
# --------------------------------------------------

print(
    "\nMissing values:",
    df.isnull().sum().sum()
)


# --------------------------------------------------
# 3. CONVERT TARGET TO INTEGER
# --------------------------------------------------

df["Class"] = df["Class"].astype(int)

print("\nClass distribution:")
print(df["Class"].value_counts())


# --------------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop(
    "Class",
    axis=1
)

y = df["Class"]


# --------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(
    "\nTraining samples:",
    X_train.shape[0]
)

print(
    "Testing samples:",
    X_test.shape[0]
)

print(
    "\nFraud cases in training set:",
    y_train.sum()
)

print(
    "Fraud cases in testing set:",
    y_test.sum()
)


# --------------------------------------------------
# 6. SCALE TIME AND AMOUNT
# --------------------------------------------------

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# --------------------------------------------------
# 7. CREATE PROCESSED DATA FOLDER
# --------------------------------------------------

os.makedirs(
    "data/processed",
    exist_ok=True
)


# --------------------------------------------------
# 8. SAVE PROCESSED DATA
# --------------------------------------------------

X_train.to_csv(
    "data/processed/X_train.csv",
    index=False
)

X_test.to_csv(
    "data/processed/X_test.csv",
    index=False
)

y_train.to_csv(
    "data/processed/y_train.csv",
    index=False
)

y_test.to_csv(
    "data/processed/y_test.csv",
    index=False
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)


print(
    "\nPreprocessing completed successfully!"
)

print(
    "Processed files saved in data/processed/"
)

print(
    "Scaler saved in models/scaler.pkl"
)