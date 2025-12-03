# breast-cancer-prediction-ml.
Machine learning project for predicting breast cancer (benign vs malignant) using the Breast Cancer Wisconsin dataset. Includes data preprocessing, EDA, multiple ML models, evaluation metrics, and feature explainability for a capstone project.

Project Overview
This project uses the Wisconsin Diagnostic Breast Cancer (WDBC) dataset to build machine learning models that classify tumors as Benign (0) or Malignant (1).
The goal is to support early breast cancer detection through data-driven prediction models.

We trained several models (Logistic Regression, SVM, Random Forest, and XGBoost), compared their performance, and selected the best-performing model based on recall, overall performance, and clinical relevance.

📂 Repository Structure
├── cleaned_train.csv
├── cleaned_test.csv
├── breast_cancer_capstone_notebook.ipynb
├── logistic_regression.pkl
├── svm_final.pkl
├── random_forest_explain.pkl
├── xgboost_model.pkl
└── README.md

🧪 Dataset

Source: Wisconsin Diagnostic Breast Cancer Dataset

Total rows: 569

Features: 30 numeric features

Target:

0 = Benign

1 = Malignant

Preprocessing Steps

✔ Removed unnecessary columns
✔ Label-encoded diagnosis
✔ Train/test split with stratification
✔ StandardScaler applied
✔ SMOTE used to balance the training set
✔ Saved cleaned datasets for reproducibility

📊 Exploratory Data Analysis (EDA)

The notebook includes:

Count plot of benign vs malignant

Histograms + class separation

Boxplots

Correlation heatmap

Automatic predictor strength (Cohen’s d)

Top Strong Predictors

radius_worst

perimeter_worst

concave_points_worst

area_worst

These features show clear separation between malignant and benign classes.

🤖 Models Trained

We trained four machine-learning classifiers:

Logistic Regression

Support Vector Machine (SVM)

Random Forest

XGBoost

A probability threshold of 0.30 was applied to improve recall (important for cancer detection).

📈 Model Comparison Results
Model	Accuracy	Precision	Recall	F1-Score	ROC-AUC
Logistic Regression	0.965	0.952	0.952	0.952	0.993
SVM (Final Model)	0.974	0.953	0.976	0.965	0.996
Random Forest	0.956	0.930	0.952	0.941	0.996
XGBoost	0.991	1.000	0.976	0.988	0.993
🏆 Final Model Choice: Support Vector Machine (SVM)

We selected SVM as the final model because:

✔ Highest Recall (0.976)

Missing a malignant case is dangerous — recall is the most important metric.

✔ Strong overall performance

High accuracy, F1-score, and ROC-AUC.

✔ Stable and consistent across thresholds

SVM maintained strong results even after threshold tuning (0.30).

🔍 Explainability Model: Random Forest

Although SVM is the final prediction model, SVM is not easily interpretable.

To make the project explainable:

✔ Random Forest feature importance

Shows which features are most influential.

✔ SHAP values

Explains individual predictions and global feature impact.

Top Influential Features (RF + SHAP)

concave_points_worst

radius_worst

perimeter_worst

area_worst

These agree with the EDA findings.

- Saved Models

This repository includes:

svm_final.pkl → Final ML model

random_forest_explain.pkl → Explainability model

logistic_regression.pkl

xgboost_model.pkl

Models can be loaded using joblib.load().

▶️ How to Run the Notebook

Install requirements:

pip install numpy pandas seaborn matplotlib scikit-learn xgboost imbalanced-learn shap joblib


Launch Jupyter:

jupyter notebook


Open:
breast_cancer_capstone_notebook.ipynb

Run all cells from top to bottom.

🧾 Summary of Key Findings

Dataset was slightly imbalanced (Benign > Malignant) → solved with SMOTE.

Many features showed strong separation, especially “worst” features.

After model comparison, SVM provided the best recall — ideal for cancer screening.

Random Forest + SHAP provided clear clinical explainability.

All cleaned datasets and models are saved for reproducibility.

🏁 Conclusion

This project demonstrates a complete machine learning pipeline for medical prediction:

Data cleaning → EDA → modeling → evaluation → explainability → deployment-ready models

The final deployed model (SVM) can be used to assist in early breast cancer screening, while Random Forest + SHAP maintain medical interpretability.
