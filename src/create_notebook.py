"""
Jupyter Notebook Generator - Student Performance Prediction System
------------------------------------------------------------------
This script programmatically generates the notebook/Student_Performance_Prediction.ipynb
file with complete markdown annotations and executable cells.
Author: Advanced Agentic Coding Assistant
"""

import json
from pathlib import Path
from utils import get_logger

logger = get_logger("NotebookGenerator")

def generate_notebook():
    notebook_path = Path(__file__).resolve().parent.parent / "notebook" / "Student_Performance_Prediction.ipynb"
    notebook_path.parent.mkdir(exist_ok=True)

    # List of cells
    cells = []

    def add_markdown(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.split("\n")]
        })

    def add_code(code_lines):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code_lines]
        })

    # --- Section 1: Introduction & Context ---
    add_markdown("""# Student Performance Prediction System
### A Supervised Machine Learning MCA Minor Project
---
**Objective:** Predict whether a student will PASS or FAIL (using logical academic grading rules) based on demographic, socio-economic, and academic attributes.

**Workflow:**
1. Import Dataset & Basic Overview
2. Data Cleaning & Duplicates Removal
3. Feature Engineering (Passing thresholds & Grading)
4. Exploratory Data Analysis (EDA with Heatmaps, Histograms, Countplots, Pairplots, Boxplots)
5. Categorical Encoding & Scaler Transformations
6. Train-Test Split (80/20)
7. Model Fitting: Logistic Regression, Decision Tree, Random Forest
8. Performance Comparisons & Metrics Evaluation (Precision, Recall, F1, ROC-AUC)
9. Model Serializations (Joblib pickles)
---""")

    # --- Section 2: Imports ---
    add_markdown("""## 1. Import Libraries
First, let's load all standard modules required for our pipeline:""")
    add_code([
        "import os",
        "import sys",
        "import joblib",
        "import pandas as pd",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.preprocessing import LabelEncoder, StandardScaler",
        "from sklearn.linear_model import LogisticRegression",
        "from sklearn.tree import DecisionTreeClassifier",
        "from sklearn.ensemble import RandomForestClassifier",
        "from sklearn.metrics import (",
        "    accuracy_score, precision_score, recall_score, f1_score,",
        "    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score",
        ")",
        "",
        "# Styling configurations",
        "plt.style.use('ggplot')",
        "sns.set_theme(style='whitegrid')",
        "%matplotlib inline"
    ])

    # --- Section 3: Data Load ---
    add_markdown("""## 2. Load Dataset
We will load the student performance data from `dataset/StudentsPerformance.csv`.""")
    add_code([
        "# In a Jupyter notebook running in notebooks/ folder, dataset is in parent directory",
        "dataset_path = '../dataset/StudentsPerformance.csv'",
        "if not os.path.exists(dataset_path):",
        "    dataset_path = 'dataset/StudentsPerformance.csv'",
        "    ",
        "df = pd.read_csv(dataset_path)",
        "print('Dataset successfully loaded.')"
    ])

    # --- Section 4: Dataset Overview ---
    add_markdown("""## 3. Dataset Overview
Let's check the size, schema, first/last few rows, statistics, and counts of null values.""")
    add_code([
        "# Check dataset shape",
        "print(f'Shape of dataset: {df.shape}')"
    ])
    add_code([
        "# Display head",
        "df.head()"
    ])
    add_code([
        "# Display tail",
        "df.tail()"
    ])
    add_code([
        "# View schema info",
        "df.info()"
    ])
    add_code([
        "# Describe descriptive statistics for numeric attributes",
        "df.describe()"
    ])
    add_code([
        "# Check for missing values",
        "print('Missing Values per Column:')",
        "print(df.isnull().sum())"
    ])
    add_code([
        "# Check for duplicates",
        "duplicates = df.duplicated().sum()",
        "print(f'Total duplicate records found: {duplicates}')"
    ])

    # --- Section 5: Data Cleaning ---
    add_markdown("""## 4. Data Cleaning
We remove duplicates and impute missing values (in case any exist). we also clean column names to lowercase and replace spaces/slashes with underscores.""")
    add_code([
        "# 1. Drop duplicates",
        "if df.duplicated().sum() > 0:",
        "    df = df.drop_duplicates().reset_index(drop=True)",
        "    print('Removed duplicates.')",
        "else:",
        "    print('No duplicates to remove.')",
        "",
        "# 2. Standardize column names",
        "column_mapping = {",
        "    'gender': 'gender',",
        "    'race/ethnicity': 'race_ethnicity',",
        "    'parental level of education': 'parental_education',",
        "    'lunch': 'lunch',",
        "    'test preparation course': 'test_preparation_course',",
        "    'math score': 'math_score',",
        "    'reading score': 'reading_score',",
        "    'writing score': 'writing_score'",
        "}",
        "cleaned_cols = {col: col.strip().lower() for col in df.columns}",
        "df = df.rename(columns=cleaned_cols)",
        "df = df.rename(columns=column_mapping)",
        "print('Column names standardized.')",
        "df.head(2)"
    ])

    # --- Section 6: Feature Engineering ---
    add_markdown("""## 5. Feature Engineering
We will create:
1. `overall_score`: The average of the three test grades.
2. `pass_status` (Target): 1 (PASS) if math, reading, AND writing scores are all >= 40, else 0 (FAIL).
3. `grade`: Standard academic classification (A+, A, B, C, D, E, F) based on pass criteria and average score.""")
    add_code([
        "# Calculate overall score",
        "df['overall_score'] = df[['math_score', 'reading_score', 'writing_score']].mean(axis=1)",
        "",
        "# Engineer binary Pass/Fail criteria",
        "df['pass_status'] = np.where(",
        "    (df['math_score'] >= 40) & ",
        "    (df['reading_score'] >= 40) & ",
        "    (df['writing_score'] >= 40),",
        "    1, 0",
        ")",
        "",
        "# Determine grades",
        "def get_grade(row):",
        "    if row['pass_status'] == 0:",
        "        return 'F'",
        "    score = row['overall_score']",
        "    if score >= 90: return 'A+'",
        "    elif score >= 80: return 'A'",
        "    elif score >= 70: return 'B'",
        "    elif score >= 60: return 'C'",
        "    elif score >= 50: return 'D'",
        "    elif score >= 40: return 'E'",
        "    else: return 'F'",
        "",
        "df['grade'] = df.apply(get_grade, axis=1)",
        "print('Features engineered. Pass distributions:')",
        "print(df['pass_status'].value_counts(normalize=True))"
    ])

    # --- Section 7: Exploratory Data Analysis ---
    add_markdown("""## 6. Exploratory Data Analysis (EDA)
Let's generate data visualizations to identify distributions and patterns.""")
    
    add_markdown("### 6.1 Correlation Heatmap")
    add_code([
        "plt.figure(figsize=(8, 6))",
        "corr_matrix = df[['math_score', 'reading_score', 'writing_score', 'overall_score', 'pass_status']].corr()",
        "sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)",
        "plt.title('Correlation Matrix of Student Scores')",
        "plt.show()"
    ])

    add_markdown("### 6.2 Countplot: Pass Status and Grades")
    add_code([
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))",
        "sns.countplot(x='pass_status', data=df, ax=axes[0], palette=['#e74c3c', '#2ecc71'])",
        "axes[0].set_xticklabels(['FAIL (0)', 'PASS (1)'])",
        "axes[0].set_title('Pass vs Fail Status')",
        "",
        "sns.countplot(x='grade', data=df, ax=axes[1], order=['A+', 'A', 'B', 'C', 'D', 'E', 'F'], palette='viridis')",
        "axes[1].set_title('Grade Distributions')",
        "plt.show()"
    ])

    add_markdown("### 6.3 Histogram distributions")
    add_code([
        "fig, axes = plt.subplots(2, 2, figsize=(14, 10))",
        "scores = ['math_score', 'reading_score', 'writing_score', 'overall_score']",
        "titles = ['Math Scores', 'Reading Scores', 'Writing Scores', 'Overall Average']",
        "colors = ['#3498db', '#9b59b6', '#e67e22', '#2ecc71']",
        "",
        "for i, col in enumerate(scores):",
        "    ax = axes[i//2, i%2]",
        "    sns.histplot(df[col], kde=True, ax=ax, color=colors[i], bins=20)",
        "    ax.axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.1f}')",
        "    ax.axvline(40, color='black', linestyle=':', label='Pass Cutoff')",
        "    ax.set_title(titles[i])",
        "    ax.legend()",
        "plt.tight_layout()",
        "plt.show()"
    ])

    add_markdown("### 6.4 Boxplots of Score distributions against Demographics")
    add_code([
        "fig, axes = plt.subplots(1, 2, figsize=(15, 6))",
        "sns.boxplot(x='parental_education', y='overall_score', data=df, ax=axes[0], palette='pastel')",
        "axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')",
        "axes[0].set_title('Overall Score vs Parental Education')",
        "",
        "sns.boxplot(x='lunch', y='overall_score', hue='gender', data=df, ax=axes[1], palette='muted')",
        "axes[1].set_title('Overall Score vs Lunch and Gender')",
        "plt.tight_layout()",
        "plt.show()"
    ])

    add_markdown("### 6.5 Pairplot")
    add_code([
        "sns.pairplot(df[['math_score', 'reading_score', 'writing_score', 'pass_status']], hue='pass_status', palette='Set1')",
        "plt.show()"
    ])

    # --- Section 8: Encoding & Scaling ---
    add_markdown("""## 7. Preprocessing transformations
We split our features, fit LabelEncoder on categorical attributes, and fit StandardScaler on numeric test scores.""")
    add_code([
        "categorical_cols = ['gender', 'race_ethnicity', 'parental_education', 'lunch', 'test_preparation_course']",
        "numerical_cols = ['math_score', 'reading_score', 'writing_score']",
        "",
        "X = df[categorical_cols + numerical_cols].copy()",
        "y = df['pass_status'].copy()",
        "",
        "# Apply categorical label encoding",
        "label_encoders = {}",
        "for col in categorical_cols:",
        "    le = LabelEncoder()",
        "    X[col] = le.fit_transform(X[col])",
        "    label_encoders[col] = le",
        "    print(f'Encoded {col}: {list(le.classes_)}')",
        "",
        "# Apply standard scaling on scores",
        "scaler = StandardScaler()",
        "X[numerical_cols] = scaler.fit_transform(X[numerical_cols])",
        "print('Scaling complete. Preprocessed features sample:')",
        "X.head()"
    ])

    # --- Section 9: Train-Test Split ---
    add_markdown("""## 8. Train-Test Split
We split the data into 80% training set and 20% test set, using stratified sampling to preserve the distribution of passing students.""")
    add_code([
        "X_train, X_test, y_train, y_test = train_test_split(",
        "    X, y, test_size=0.2, random_state=42, stratify=y",
        ")",
        "print(f'X_train size: {X_train.shape}, X_test size: {X_test.shape}')"
    ])

    # --- Section 10: Model Training ---
    add_markdown("""## 9. Model Training and Comparison
We fit and test:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
Then compare metrics in a dataframe.""")
    add_code([
        "models = {",
        "    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),",
        "    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),",
        "    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)",
        "}",
        "",
        "results = {}",
        "for name, model in models.items():",
        "    model.fit(X_train, y_train)",
        "    preds = model.predict(X_test)",
        "    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else preds",
        "    ",
        "    # Metrics",
        "    acc = accuracy_score(y_test, preds)",
        "    prec = precision_score(y_test, preds, zero_division=0)",
        "    rec = recall_score(y_test, preds)",
        "    f1 = f1_score(y_test, preds)",
        "    ",
        "    results[name] = {",
        "        'model_obj': model,",
        "        'Accuracy': acc,",
        "        'Precision': prec,",
        "        'Recall': rec,",
        "        'F1-Score': f1,",
        "        'probs': probs,",
        "        'preds': preds",
        "    }",
        "    print(f'{name} completed.')",
        "",
        "# Metrics Comparison Table",
        "metrics_data = {",
        "    name: {",
        "        'Accuracy': results[name]['Accuracy'],",
        "        'Precision': results[name]['Precision'],",
        "        'Recall': results[name]['Recall'],",
        "        'F1-Score': results[name]['F1-Score']",
        "    } for name in results",
        "}",
        "metrics_df = pd.DataFrame(metrics_data).T",
        "metrics_df"
    ])

    # --- Section 11: Best Model Evaluations ---
    add_markdown("""## 10. Select and Evaluate Best Model
We select the model with the highest F1-Score, visualize its confusion matrix, check ROC-AUC metrics, and extract feature importances.""")
    add_code([
        "best_model_name = metrics_df['F1-Score'].idxmax()",
        "print(f'Best Model Selected: {best_model_name}')",
        "best_model_results = results[best_model_name]",
        "y_pred = best_model_results['preds']",
        "y_prob = best_model_results['probs']",
        "",
        "print('\\n=== Classification Report ===')",
        "print(classification_report(y_test, y_pred, target_names=['FAIL', 'PASS']))"
    ])

    add_markdown("### 10.1 Confusion Matrix Visualization")
    add_code([
        "cm = confusion_matrix(y_test, y_pred)",
        "plt.figure(figsize=(5, 4))",
        "sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False,",
        "            xticklabels=['FAIL', 'PASS'], yticklabels=['FAIL', 'PASS'])",
        "plt.title(f'Confusion Matrix - {best_model_name}')",
        "plt.xlabel('Predicted')",
        "plt.ylabel('True')",
        "plt.show()"
    ])

    add_markdown("### 10.2 ROC Curve Comparison")
    add_code([
        "plt.figure(figsize=(7, 5))",
        "for name, m_results in results.items():",
        "    fpr, tpr, _ = roc_curve(y_test, m_results['probs'])",
        "    roc_auc = auc(fpr, tpr)",
        "    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')",
        "",
        "plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')",
        "plt.xlabel('False Positive Rate')",
        "plt.ylabel('True Positive Rate')",
        "plt.title('ROC Curves Comparison')",
        "plt.legend(loc='lower right')",
        "plt.show()"
    ])

    add_markdown("### 10.3 Feature Importances (Random Forest)")
    add_code([
        "rf_model = models['Random Forest']",
        "importances = rf_model.feature_importances_",
        "indices = np.argsort(importances)[::-1]",
        "features = categorical_cols + numerical_cols",
        "sorted_features = [features[i] for i in indices]",
        "",
        "plt.figure(figsize=(10, 5))",
        "sns.barplot(x=importances[indices], y=sorted_features, palette='viridis')",
        "plt.title('Feature Importances - Random Forest')",
        "plt.xlabel('Importance Score')",
        "plt.ylabel('Feature')",
        "plt.show()"
    ])

    # --- Section 12: Serialize Model ---
    add_markdown("""## 11. Save Model and Preprocessing Assets
Finally, we serialize the best trained model and export scaler and label encoders using joblib.""")
    add_code([
        "os.makedirs('../saved_model', exist_ok=True)",
        "os.makedirs('saved_model', exist_ok=True)",
        "",
        "# Save Best Model",
        "best_model_obj = best_model_results['model_obj']",
        "try:",
        "    joblib.dump(best_model_obj, '../saved_model/model.pkl')",
        "    joblib.dump(label_encoders, '../saved_model/label_encoders.pkl')",
        "    joblib.dump(scaler, '../saved_model/scaler.pkl')",
        "    print('Assets successfully saved in ../saved_model/ directory.')",
        "except:",
        "    joblib.dump(best_model_obj, 'saved_model/model.pkl')",
        "    joblib.dump(label_encoders, 'saved_model/label_encoders.pkl')",
        "    joblib.dump(scaler, 'saved_model/scaler.pkl')",
        "    print('Assets successfully saved in saved_model/ directory.')"
    ])

    # Compile the notebook dict structure
    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Write notebook
    logger.info(f"Writing Jupyter notebook to {notebook_path}...")
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2)
    logger.info("Jupyter notebook created successfully.")

if __name__ == "__main__":
    generate_notebook()
