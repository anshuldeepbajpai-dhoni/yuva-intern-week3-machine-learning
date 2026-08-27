"""
Yuva Intern Internship
Week 3 - Machine Learning Model Development

Project:
Customer Churn Prediction

Purpose:
Train, compare, validate, and save machine learning models.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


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

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Encode target
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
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
                SimpleImputer(strategy="most_frequent")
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
# MODEL DEFINITIONS
# ============================================================

def create_models():

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=42
            )
    }

    return models


# ============================================================
# CROSS VALIDATION
# ============================================================

def cross_validate_models(
    X_train,
    y_train,
    preprocessor,
    models
):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []

    print("\n" + "=" * 70)
    print("5-FOLD CROSS-VALIDATION")
    print("=" * 70)

    for name, model in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        result = {
            "Model": name,
            "Accuracy": scores[
                "test_accuracy"
            ].mean(),
            "Precision": scores[
                "test_precision"
            ].mean(),
            "Recall": scores[
                "test_recall"
            ].mean(),
            "F1-Score": scores[
                "test_f1"
            ].mean(),
            "ROC-AUC": scores[
                "test_roc_auc"
            ].mean()
        }

        results.append(result)

        print(
            f"\n{name}"
            f"\nAccuracy : {result['Accuracy']:.4f}"
            f"\nPrecision: {result['Precision']:.4f}"
            f"\nRecall   : {result['Recall']:.4f}"
            f"\nF1-Score : {result['F1-Score']:.4f}"
            f"\nROC-AUC  : {result['ROC-AUC']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC-AUC",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    return results_df


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def tune_random_forest(
    X_train,
    y_train,
    preprocessor
):

    print("\n" + "=" * 70)
    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 70)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced"
                )
            )
        ]
    )

    parameter_grid = {
        "model__n_estimators": [
            100,
            200
        ],
        "model__max_depth": [
            None,
            10,
            20
        ],
        "model__min_samples_split": [
            2,
            5
        ]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    search.fit(
        X_train,
        y_train
    )

    print("\nBest Parameters:")
    print(search.best_params_)

    print(
        f"\nBest Cross-Validation ROC-AUC: "
        f"{search.best_score_:.4f}"
    )

    return search.best_estimator_


# ============================================================
# TEST SET EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "Accuracy":
            accuracy_score(
                y_test,
                predictions
            ),

        "Precision":
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "F1-Score":
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "ROC-AUC":
            roc_auc_score(
                y_test,
                probabilities
            )
    }

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("YUVA INTERN INTERNSHIP")
    print("WEEK 3 - MACHINE LEARNING MODEL DEVELOPMENT")
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 70)

    # Load
    df = load_data()

    # Clean
    df = clean_data(df)

    # Features and target
    X = df.drop(
        columns=["Churn"]
    )

    y = df["Churn"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(
        f"\nTraining samples: {len(X_train)}"
    )

    print(
        f"Testing samples : {len(X_test)}"
    )

    # Preprocessor
    preprocessor = create_preprocessor(X)

    # Models
    models = create_models()

    # Cross-validation
    comparison = cross_validate_models(
        X_train,
        y_train,
        preprocessor,
        models
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(
            index=False
        )
    )

    # Tune Random Forest
    best_model = tune_random_forest(
        X_train,
        y_train,
        preprocessor
    )

    # Evaluate tuned model
    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    print("\n" + "=" * 70)
    print("FINAL TEST SET PERFORMANCE")
    print("=" * 70)

    for metric, value in test_metrics.items():
        print(
            f"{metric:<12}: {value:.4f}"
        )

    # Save metrics
    metrics_df = pd.DataFrame(
        [test_metrics]
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "final_model_metrics.csv",
        index=False
    )

    # Save best model
    model_path = (
        MODEL_DIR /
        "best_model.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print(
        f"\nBest model saved to:"
        f"\n{model_path}"
    )

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()