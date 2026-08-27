# Week 3 – Python-Based Machine Learning Model Development and Evaluation

## Yuva Intern Internship

### Project Title
**Customer Churn Prediction – Machine Learning Model Development and Evaluation**

---

## 📌 Project Overview

This project is completed as part of **Week 3 of the Yuva Intern Data Science Internship**.

The objective of this project is to develop and evaluate a Machine Learning classification system for predicting customer churn using Python.

Customer churn prediction is formulated as a **binary classification problem**, where the model predicts whether a customer is likely to churn or remain with the service.

The project implements a complete Machine Learning workflow including data preprocessing, feature engineering, model selection, training, cross-validation, hyperparameter tuning, evaluation, and model persistence.

---

## 🎯 Objectives

The main objectives are:

- Define a practical Machine Learning problem.
- Prepare customer data for Machine Learning.
- Handle missing values.
- Convert categorical variables into numerical representations.
- Scale numerical features.
- Split data into training and testing sets.
- Train multiple classification algorithms.
- Compare model performance.
- Perform cross-validation.
- Tune model hyperparameters.
- Evaluate the final model.
- Generate evaluation metrics and visualizations.
- Save the trained Machine Learning model.

---

# 📊 Dataset

The project uses a customer churn dataset containing:

- **1,000 customer records**
- **21 columns**
- Numerical and categorical features
- `Churn` as the target variable

### Target Variable

```text
Churn

Target encoding:

No  → 0
Yes → 1
🔬 Machine Learning Problem
Problem Type

Supervised Binary Classification

Input

Customer demographic, service, contract, payment, tenure, and billing information.

Output
0 → Customer does not churn
1 → Customer churns
🏗️ Machine Learning Workflow
Customer Dataset
       ↓
Data Cleaning
       ↓
Feature / Target Separation
       ↓
Train-Test Split
       ↓
Missing Value Handling
       ↓
Categorical Encoding
       ↓
Numerical Scaling
       ↓
Model Training
       ↓
Cross-Validation
       ↓
Hyperparameter Tuning
       ↓
Model Evaluation
       ↓
Model Saving
🧹 Data Preprocessing

The preprocessing pipeline performs the following operations.

1. Duplicate Removal

Duplicate customer records are removed before model development.

df.drop_duplicates()
2. Identifier Removal

The customerID column is removed because it is an identifier rather than a predictive feature.

3. Data Type Conversion

The TotalCharges column is converted to a numerical data type.

Invalid values are converted into missing values and handled by the preprocessing pipeline.

4. Target Encoding

The target variable is converted:

No  → 0
Yes → 1
5. Missing Value Imputation

Numerical variables use:

Median Imputation

Categorical variables use:

Most-Frequent Imputation
6. Categorical Encoding

Categorical features are transformed using:

OneHotEncoder

Unknown categories are handled safely using:

handle_unknown="ignore"
7. Numerical Scaling

Numerical variables are standardized using:

StandardScaler
🤖 Machine Learning Models

Four classification algorithms are evaluated.

1. Logistic Regression

Used as an interpretable baseline classification model.

2. Decision Tree

Used to capture non-linear decision boundaries and rule-based relationships.

3. Random Forest

An ensemble learning algorithm that combines multiple decision trees.

It is also used for the final hyperparameter-tuning stage.

4. Gradient Boosting

An ensemble method that builds models sequentially to improve predictive performance.

🔄 Cross-Validation

The project uses:

Stratified 5-Fold Cross-Validation

Stratification preserves the proportion of churn and non-churn cases across folds.

The following metrics are evaluated during cross-validation:

Accuracy
Precision
Recall
F1-Score
ROC-AUC
⚙️ Hyperparameter Tuning

Random Forest hyperparameters are optimized using:

GridSearchCV

The parameters considered include:

n_estimators
max_depth
min_samples_split

The optimization objective is:

ROC-AUC

The final trained model is selected based on cross-validation performance and subsequently evaluated on the held-out test set.

📈 Model Evaluation

The following evaluation metrics are used.

Metric	Purpose
Accuracy	Overall prediction correctness
Precision	Correctness of positive predictions
Recall	Ability to identify churn customers
F1-Score	Balance between precision and recall
ROC-AUC	Overall classification discrimination
Confusion Matrix	Detailed prediction errors
📊 Model Comparison

The implemented system compares:

Logistic Regression
Decision Tree
Random Forest
Gradient Boosting

The cross-validation results are saved to:

outputs/model_comparison.csv
🧪 Final Model Performance

The final tuned model is evaluated on the held-out test set.

The evaluation results are stored in:

outputs/final_model_metrics.csv
outputs/evaluation_metrics.csv

The current experiment produced approximately:

Metric	Score
Accuracy	0.8000
Precision	0.4615
Recall	0.1538
F1-Score	0.2308
ROC-AUC	0.7138

These values represent the current experimental result for this project configuration.

Because recall is relatively low, future iterations should investigate decision-threshold optimization and class-imbalance strategies rather than relying on accuracy alone.

📉 Evaluation Visualizations

The evaluation stage generates:

Confusion Matrix
outputs/confusion_matrix.png

Shows:

True Negatives
True Positives
False Negatives
False Positives
ROC Curve
outputs/roc_curve.png

Shows the model's ability to distinguish churn and non-churn customers across classification thresholds.

Feature Importance
outputs/feature_importance.png

Displays the most influential features identified by the Random Forest model.

📁 Project Structure
yuva-intern-week3-machine-learning/
│
├── data/
│   └── customer_churn.csv
│
├── diagrams/
│   └── ml_workflow.png
│
├── outputs/
│   ├── model_comparison.csv
│   ├── final_model_metrics.csv
│   ├── evaluation_metrics.csv
│   ├── classification_report.csv
│   ├── feature_importance.csv
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── models/
│   ├── best_model.pkl
│   └── preprocessing_pipeline.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── .gitignore
├── README.md
├── requirements.txt
├── Week_3_ML_Model_Development_and_Evaluation_Plan.docx
└── week3_description.txt
🛠️ Technologies Used
Technology	Purpose
Python	Programming language
Pandas	Data manipulation
NumPy	Numerical computing
Scikit-learn	Machine Learning
Matplotlib	Visualization
Seaborn	Statistical visualization
Joblib	Model serialization
Git	Version control
GitHub	Repository hosting
VS Code	Development environment
📦 Installation

Clone the repository:

git clone https://github.com/anshuldeepbajpai-dhoni/yuva-intern-week3-machine-learning.git

Navigate to the project:

cd yuva-intern-week3-machine-learning

Install dependencies:

pip install -r requirements.txt
▶️ Running the Project
Step 1 – Preprocessing
python src/preprocessing.py

This prepares the dataset and creates the preprocessing pipeline.

Step 2 – Model Training
python src/train_model.py

This:

Trains four Machine Learning models.
Performs 5-fold cross-validation.
Compares model performance.
Performs Random Forest hyperparameter tuning.
Evaluates the final model.
Saves the best model.
Step 3 – Model Evaluation
python src/evaluate_model.py

This generates:

Evaluation metrics
Classification report
Confusion matrix
ROC curve
Feature importance
💾 Saved Model

The best trained model is saved as:

models/best_model.pkl

The preprocessing pipeline is saved as:

models/preprocessing_pipeline.pkl

The model can later be integrated into a prediction API or application.

📄 Project Report

The detailed Week 3 report is available at:

Week_3_ML_Model_Development_and_Evaluation_Plan.docx

The report covers:

Problem definition
Data preprocessing
Feature engineering
Model selection
Training strategy
Evaluation metrics
Cross-validation
Hyperparameter tuning
Deployment concept
Challenges and mitigation
Machine Learning workflow diagram
32-hour project timeline
⏱️ Planned Work Allocation

The project is planned for approximately 32 hours.

Activity	Hours
Problem and ML formulation	4
Preprocessing and feature strategy	6
Model selection	5
Training and hyperparameter strategy	5
Evaluation and validation	5
Deployment concept and monitoring	3
Documentation and review	4
Total	32
⚠️ Challenges and Future Improvements

Potential improvements include:

Class-imbalance handling
Decision-threshold optimization
Additional feature engineering
More extensive hyperparameter optimization
Model explainability
Calibration analysis
Data drift monitoring
Production API deployment
Automated model retraining

The relatively low recall in the current experiment indicates that identifying churn customers more effectively should be a priority for future iterations.

✅ Project Status

Week 3 – Completed

The Machine Learning development and evaluation pipeline has been successfully implemented.

The project includes:

Data preprocessing
Feature transformation
Multiple ML algorithms
Cross-validation
Hyperparameter tuning
Model comparison
Test-set evaluation
Performance visualizations
Model serialization
👨‍💻 Author

Anshul Deep Bajpai

Internship: Yuva Intern Internship

Domain: Data Science

Assignment: Week 3 – Python-Based Machine Learning Model Development and Evaluation

📝 Conclusion

This project demonstrates an end-to-end Python-based Machine Learning workflow for customer churn prediction. The implementation combines systematic preprocessing, multiple classification algorithms, stratified cross-validation, hyperparameter tuning, and comprehensive evaluation.

The project provides a foundation for extending the model into a production-oriented churn prediction system while highlighting important areas for future improvement, particularly recall optimization and class-imbalance management.