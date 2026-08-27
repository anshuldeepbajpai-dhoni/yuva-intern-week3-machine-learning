"""
Yuva Intern Internship
Week 3 - Machine Learning Model Development

Project:
Customer Churn Prediction

Purpose:
Prepare customer churn data for machine learning.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ============================================================
# CLEAN DATA
# ============================================================

def clean_data(df):
    """
    Clean basic dataset issues.
    """

    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove customer identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Convert target into binary values
    if "Churn" not in df.columns:
        raise ValueError(
            "Target column 'Churn' not found."
        )

    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


# ============================================================
# PREPARE FEATURES AND TARGET
# ============================================================

def prepare_features(df):

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    return X, y


# ============================================================
# IDENTIFY COLUMN TYPES
# ============================================================

def identify_columns(X):

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    return numerical_columns, categorical_columns


# ============================================================
# CREATE PREPROCESSING PIPELINE
# ============================================================

def create_preprocessing_pipeline(
    numerical_columns,
    categorical_columns
):

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    return preprocessor


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# SAVE DATA
# ============================================================

def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test
):

    train_data = X_train.copy()
    train_data["Churn"] = y_train.values

    test_data = X_test.copy()
    test_data["Churn"] = y_test.values

    train_data.to_csv(
        OUTPUT_DIR / "train_data.csv",
        index=False
    )

    test_data.to_csv(
        OUTPUT_DIR / "test_data.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("YUVA INTERN INTERNSHIP")
    print("WEEK 3 - MACHINE LEARNING PREPROCESSING")
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 70)

    # Load
    df = load_data()

    print("\nOriginal Dataset Shape:")
    print(df.shape)

    # Clean
    df = clean_data(df)

    print("\nCleaned Dataset Shape:")
    print(df.shape)

    # Features and target
    X, y = prepare_features(df)

    print("\nFeature Shape:")
    print(X.shape)

    print("\nTarget Distribution:")
    print(y.value_counts())

    # Identify columns
    numerical_columns, categorical_columns = identify_columns(X)

    print("\nNumerical Columns:")
    for column in numerical_columns:
        print(f"- {column}")

    print("\nCategorical Columns:")
    for column in categorical_columns:
        print(f"- {column}")

    # Pipeline
    preprocessor = create_preprocessing_pipeline(
        numerical_columns,
        categorical_columns
    )

    # Split
    X_train, X_test, y_train, y_test = split_data(
        X,
        y
    )

    print("\nTraining Samples:")
    print(len(X_train))

    print("\nTesting Samples:")
    print(len(X_test))

    # Fit preprocessing ONLY on training data
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("\nProcessed Training Shape:")
    print(X_train_processed.shape)

    print("\nProcessed Testing Shape:")
    print(X_test_processed.shape)

    # Save preprocessing pipeline
    pipeline_path = (
        MODEL_DIR /
        "preprocessing_pipeline.pkl"
    )

    joblib.dump(
        preprocessor,
        pipeline_path
    )

    print("\nPreprocessing pipeline saved:")
    print(pipeline_path)

    # Save split data
    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nTrain/test data saved.")

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()