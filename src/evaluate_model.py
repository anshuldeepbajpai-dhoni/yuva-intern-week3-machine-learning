"""
Yuva Intern Internship
Week 3 - Machine Learning Model Evaluation

Project:
Customer Churn Prediction

Purpose:
Evaluate the trained customer churn model and generate
performance metrics and visualization outputs.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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

    df = df.drop_duplicates()

    if "customerID" in df.columns:
        df = df.drop(
            columns=["customerID"]
        )

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_PATH}\n\n"
            "Run train_model.py first."
        )

    return joblib.load(
        MODEL_PATH
    )


# ============================================================
# PREPARE TEST DATA
# ============================================================

def prepare_test_data(df):

    X = df.drop(
        columns=["Churn"]
    )

    y = df["Churn"]

    from sklearn.model_selection import train_test_split

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_test, y_test


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_metrics(
    y_test,
    predictions,
    probabilities
):

    metrics = {
        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test,
            probabilities
        )
    }

    return metrics


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    y_test,
    predictions
):

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(
        figsize=(7, 6)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Churn",
            "Churn"
        ],
        yticklabels=[
            "No Churn",
            "Churn"
        ]
    )

    plt.title(
        "Customer Churn Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "Actual Label"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ============================================================
# ROC CURVE
# ============================================================

def plot_roc_curve(
    y_test,
    probabilities
):

    false_positive_rate, true_positive_rate, _ = (
        roc_curve(
            y_test,
            probabilities
        )
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"ROC-AUC = {auc_score:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title(
        "ROC Curve - Customer Churn Prediction"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "roc_curve.png",
        dpi=300
    )

    plt.close()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def plot_feature_importance(model):

    try:

        preprocessor = model.named_steps[
            "preprocessor"
        ]

        classifier = model.named_steps[
            "model"
        ]

        feature_names = (
            preprocessor
            .get_feature_names_out()
        )

        if not hasattr(
            classifier,
            "feature_importances_"
        ):
            print(
                "\nFeature importance is not "
                "available for this model."
            )
            return

        importance = (
            classifier.feature_importances_
        )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        importance_df = (
            importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
            .head(15)
        )

        importance_df.to_csv(
            OUTPUT_DIR /
            "feature_importance.csv",
            index=False
        )

        plt.figure(
            figsize=(10, 7)
        )

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature"
        )

        plt.title(
            "Top 15 Feature Importances"
        )

        plt.xlabel(
            "Importance"
        )

        plt.ylabel(
            "Feature"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            "feature_importance.png",
            dpi=300
        )

        plt.close()

    except Exception as error:

        print(
            f"\nFeature importance could not "
            f"be generated: {error}"
        )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def save_classification_report(
    y_test,
    predictions
):

    report = classification_report(
        y_test,
        predictions,
        target_names=[
            "No Churn",
            "Churn"
        ],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
        OUTPUT_DIR /
        "classification_report.csv"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "No Churn",
                "Churn"
            ],
            zero_division=0
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("YUVA INTERN INTERNSHIP")
    print("WEEK 3 - MODEL EVALUATION")
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 70)

    # Load
    df = load_data()

    # Clean
    df = clean_data(df)

    # Load trained model
    model = load_model()

    # Test data
    X_test, y_test = prepare_test_data(
        df
    )

    print(
        f"\nTest samples: {len(X_test)}"
    )

    # Predictions
    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # Metrics
    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE")
    print("=" * 70)

    for metric, value in metrics.items():

        print(
            f"{metric:<12}: {value:.4f}"
        )

    # Save metrics
    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        OUTPUT_DIR /
        "evaluation_metrics.csv",
        index=False
    )

    # Visualizations
    plot_confusion_matrix(
        y_test,
        predictions
    )

    plot_roc_curve(
        y_test,
        probabilities
    )

    plot_feature_importance(
        model
    )

    # Classification report
    save_classification_report(
        y_test,
        predictions
    )

    print("\n" + "=" * 70)
    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"\nOutputs saved to:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()