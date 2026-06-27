"""
Model Training and EDA Pipeline - Student Performance Prediction System
----------------------------------------------------------------------
This script executes the machine learning training pipeline:
1. Loads and preprocesses the dataset.
2. Performs Exploratory Data Analysis (EDA) and saves plots.
3. Splits data into training and test sets.
4. Trains three algorithms: Logistic Regression, Decision Tree, and Random Forest.
5. Evaluates and compares models using standard classification metrics.
6. Saves the best model (using joblib) to disk.
7. Generates training evaluation visualizations (Accuracy chart, Confusion Matrix, ROC curve, Feature Importance).

Author: Advanced Agentic Coding Assistant
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# Set style for professional charts
plt.style.use('ggplot')
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

from utils import get_logger
logger = get_logger("TrainModel")

class StudentPerformanceTrainer:
    """
    Handles the Exploratory Data Analysis, Training, Evaluation, and Saving of Models.
    """
    def __init__(self, data_path: str = "dataset/StudentsPerformance.csv", output_dir: str = "saved_model", graphs_dir: str = "graphs"):
        self.root_dir = Path(__file__).resolve().parent.parent
        self.data_path = self.root_dir / data_path
        self.output_dir = self.root_dir / output_dir
        self.graphs_dir = self.root_dir / graphs_dir
        
        self.output_dir.mkdir(exist_ok=True)
        self.graphs_dir.mkdir(exist_ok=True)
        
        # We will import preprocessing dynamically to avoid circular import issues
        from preprocessing import StudentDataPreprocessor
        self.preprocessor = StudentDataPreprocessor()
        
    def run_eda(self, df: pd.DataFrame):
        """
        Generates and saves professional EDA visualizations.
        """
        logger.info("Starting Exploratory Data Analysis (EDA)...")
        
        # Clean column names & engineer features for plotting raw/semi-raw distributions
        df_plot = self.preprocessor.clean_column_names(df)
        df_plot = self.preprocessor.handle_missing_and_duplicates(df_plot)
        df_plot = self.preprocessor.engineer_features(df_plot)
        
        # 1. Heatmap (Correlation of scores & pass status)
        logger.info("Generating Correlation Heatmap...")
        plt.figure(figsize=(8, 6))
        numeric_df = df_plot[['math_score', 'reading_score', 'writing_score', 'overall_score', 'pass_status']]
        corr_matrix = numeric_df.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, square=True)
        plt.title('Correlation Matrix of Student Scores', pad=15)
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'heatmap.png', dpi=300)
        plt.close()
        
        # 2. Countplot (Student Grade and Pass Status distributions)
        logger.info("Generating Countplot of Pass/Fail distributions...")
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Pass status distribution
        sns.countplot(x='pass_status', data=df_plot, ax=axes[0], palette=['#e74c3c', '#2ecc71'])
        axes[0].set_xticklabels(['FAIL (Score < 40)', 'PASS (Score >= 40)'])
        axes[0].set_title('Pass vs Fail Status Distribution')
        axes[0].set_xlabel('Result')
        axes[0].set_ylabel('Number of Students')
        
        # Add labels to countplot
        for p in axes[0].patches:
            axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height() + 5),
                            ha='center', va='baseline', fontsize=11, color='black', weight='bold')

        # Grade distribution
        grade_order = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']
        sns.countplot(x='grade', data=df_plot, ax=axes[1], order=grade_order, palette='viridis')
        axes[1].set_title('Student Grade Distribution')
        axes[1].set_xlabel('Grade')
        axes[1].set_ylabel('Number of Students')
        
        for p in axes[1].patches:
            axes[1].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height() + 3),
                            ha='center', va='baseline', fontsize=10, color='black', weight='bold')
            
        plt.suptitle("Student Performance and Grade Counts", y=0.98)
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'countplot.png', dpi=300)
        plt.close()
        
        # 3. Histogram (Distribution of math, reading, writing, and overall scores)
        logger.info("Generating Score Histograms...")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        scores_cols = ['math_score', 'reading_score', 'writing_score', 'overall_score']
        titles = ['Math Score Distribution', 'Reading Score Distribution', 'Writing Score Distribution', 'Overall Score Distribution']
        colors = ['#3498db', '#9b59b6', '#e67e22', '#2ecc71']
        
        for i, col in enumerate(scores_cols):
            ax = axes[i // 2, i % 2]
            sns.histplot(df_plot[col], kde=True, ax=ax, color=colors[i], bins=20)
            ax.axvline(df_plot[col].mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {df_plot[col].mean():.1f}')
            ax.axvline(40, color='black', linestyle=':', linewidth=1.5, label='Pass Cutoff (40)')
            ax.set_title(titles[i])
            ax.set_xlabel('Score')
            ax.set_ylabel('Density/Frequency')
            ax.legend()
            
        plt.suptitle("Distribution of Academic Performance Scores", y=0.98)
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'histogram.png', dpi=300)
        plt.close()
        
        # 4. Pairplot (Pairwise scores correlation colored by pass status)
        logger.info("Generating Pairplot...")
        plt.figure(figsize=(10, 8))
        # Keep numeric columns and target pass_status for Hue
        pairplot_df = df_plot[['math_score', 'reading_score', 'writing_score', 'pass_status']].copy()
        pairplot_df['pass_status'] = pairplot_df['pass_status'].map({1: 'PASS', 0: 'FAIL'})
        pp = sns.pairplot(pairplot_df, hue='pass_status', palette={'PASS': '#2ecc71', 'FAIL': '#e74c3c'}, diag_kind='kde')
        pp.figure.suptitle('Pairwise Academic Scores Colored by Pass/Fail Status', y=1.02)
        pp.savefig(self.graphs_dir / 'pairplot.png', dpi=300)
        plt.close()
        
        logger.info("EDA visualizations saved successfully.")

    def train_and_evaluate(self):
        """
        Loads preprocessed data, splits into train/test, trains models, evaluates metrics,
        selects the best model, and saves all outputs.
        """
        # Load dataset
        raw_df = self.preprocessor.load_data(str(self.data_path))
        
        # Run EDA first
        self.run_eda(raw_df)
        
        # Preprocess features & target
        logger.info("Preprocessing dataset for training...")
        X, y = self.preprocessor.fit_transform(raw_df)
        
        # Train-Test Split (80% train, 20% test)
        logger.info("Splitting dataset into train and test sets (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        logger.info(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
        
        # Initialize Models
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        }
        
        results = {}
        trained_models = {}
        
        # Train and Evaluate each model
        for name, model in models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            
            # Predict
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
            
            # Compute metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            results[name] = {
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "y_pred": y_pred,
                "y_prob": y_prob
            }
            logger.info(f"{name} Results - Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
            
        # Display accuracy comparison table
        metrics_df = pd.DataFrame({
            name: {
                "Accuracy": res["Accuracy"],
                "Precision": res["Precision"],
                "Recall": res["Recall"],
                "F1-Score": res["F1-Score"]
            } for name, res in results.items()
        }).T
        
        logger.info("\n=== Model Metrics Comparison Table ===\n" + metrics_df.to_string())
        
        # Save metrics to CSV for the dashboard
        metrics_df.to_csv(self.output_dir / "model_metrics.csv")
        
        # Identify the best model based on F1-Score (balances precision and recall)
        # In case of tie, check Accuracy
        best_model_name = metrics_df["F1-Score"].idxmax()
        best_model = trained_models[best_model_name]
        logger.info(f"Best model selected: {best_model_name}")
        
        # Save best model to disk
        best_model_path = self.output_dir / "model.pkl"
        logger.info(f"Saving best model '{best_model_name}' to {best_model_path}")
        joblib.dump(best_model, best_model_path)
        
        # Save metadata info about the best model
        with open(self.output_dir / "model_info.txt", "w") as f:
            f.write(f"Best Model: {best_model_name}\n")
            f.write(f"Accuracy: {results[best_model_name]['Accuracy']:.4f}\n")
            f.write(f"F1-Score: {results[best_model_name]['F1-Score']:.4f}\n")
            f.write(f"Precision: {results[best_model_name]['Precision']:.4f}\n")
            f.write(f"Recall: {results[best_model_name]['Recall']:.4f}\n")
            
        # Generate Training charts
        self.plot_training_charts(results, trained_models, X_train.columns, X_test, y_test, best_model_name)
        
    def plot_training_charts(self, results, trained_models, feature_names, X_test, y_test, best_model_name):
        """
        Generates and saves confusion matrix, accuracy chart, feature importance, and ROC curve.
        """
        logger.info("Generating training evaluation charts...")
        
        # 1. Accuracy & F1-Score Comparison Bar Chart
        logger.info("Generating Accuracy Comparison Bar Chart...")
        comparison_data = []
        for name, metrics in results.items():
            comparison_data.append({
                "Model": name,
                "Metric": "Accuracy",
                "Value": metrics["Accuracy"]
            })
            comparison_data.append({
                "Model": name,
                "Metric": "F1-Score",
                "Value": metrics["F1-Score"]
            })
        comparison_df = pd.DataFrame(comparison_data)
        
        plt.figure(figsize=(8, 5))
        ax = sns.barplot(x="Model", y="Value", hue="Metric", data=comparison_df, palette="muted")
        plt.title("Model Performance Comparison (Accuracy & F1-Score)")
        plt.ylim(0, 1.1)
        plt.ylabel("Score")
        plt.xlabel("Model Type")
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f'{height:.2f}', (p.get_x() + p.get_width()/2., height + 0.02),
                            ha='center', va='baseline', fontsize=9, color='black', weight='bold')
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'accuracy_chart.png', dpi=300)
        plt.close()
        
        # 2. Confusion Matrix of the Best Model
        logger.info(f"Generating Confusion Matrix for best model ({best_model_name})...")
        best_preds = results[best_model_name]["y_pred"]
        cm = confusion_matrix(y_test, best_preds)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False,
                    xticklabels=["FAIL (0)", "PASS (1)"],
                    yticklabels=["FAIL (0)", "PASS (1)"])
        plt.title(f"Confusion Matrix\nBest Model: {best_model_name}")
        plt.ylabel("True Class")
        plt.xlabel("Predicted Class")
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'confusion_matrix.png', dpi=300)
        plt.close()
        
        # 3. ROC Curve
        logger.info("Generating ROC Curves comparison...")
        plt.figure(figsize=(8, 6))
        for name, metrics in results.items():
            fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
            
        plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (1 - Specificity)')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'roc_curve.png', dpi=300)
        plt.close()
        
        # 4. Feature Importance for Tree-based models (Random Forest)
        rf_model = trained_models["Random Forest"]
        logger.info("Generating Feature Importance Chart (Random Forest)...")
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Feature names nicely formatted
        formatted_features = [f.replace('_', ' ').title() for f in feature_names]
        sorted_features = [formatted_features[i] for i in indices]
        sorted_importances = importances[indices]
        
        plt.figure(figsize=(10, 5))
        sns.barplot(x=sorted_importances, y=sorted_features, palette="viridis")
        plt.title("Feature Importance - Random Forest Model")
        plt.xlabel("Relative Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(self.graphs_dir / 'feature_importance.png', dpi=300)
        plt.close()
        
        # Print classification report to console
        logger.info(f"\n=== Best Model ({best_model_name}) Classification Report ===\n" + 
                    classification_report(y_test, best_preds, target_names=["FAIL", "PASS"]))

if __name__ == "__main__":
    try:
        trainer = StudentPerformanceTrainer()
        trainer.train_and_evaluate()
        logger.info("Model Training pipeline completed successfully.")
    except Exception as e:
        logger.exception("Model training script failed.")
