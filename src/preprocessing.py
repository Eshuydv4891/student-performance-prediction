"""
Data Preprocessing Module - Student Performance Prediction System
-----------------------------------------------------------------
This script defines the StudentDataPreprocessor class responsible for:
1. Data loading and validation.
2. Handling missing values and duplicates.
3. Feature engineering (overall score, target binary classification "Pass_Status", and categorical "Grade").
4. Categorical label encoding and numerical scaling.
5. Saving/loading preprocessing assets (label encoders, scalers) for model inference.

Author: Advanced Agentic Coding Assistant
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict, Any

# Setup logger
from utils import get_logger
logger = get_logger("Preprocessing")

class StudentDataPreprocessor:
    """
    Handles preprocessing pipeline of raw student data.
    """
    def __init__(self, saved_model_dir: str = "saved_model"):
        self.root_dir = Path(__file__).resolve().parent.parent
        self.saved_model_dir = self.root_dir / saved_model_dir
        self.saved_model_dir.mkdir(exist_ok=True)
        
        # Encoders and scaler placeholders
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: StandardScaler = StandardScaler()
        
        # Define columns configuration
        self.categorical_cols = [
            'gender', 'race_ethnicity', 'parental_education', 
            'lunch', 'test_preparation_course'
        ]
        self.numerical_cols = ['math_score', 'reading_score', 'writing_score']
        self.target_col = 'pass_status'  # Binary target: 1 = PASS, 0 = FAIL

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Loads dataset from the specified CSV file path.
        """
        path = Path(filepath)
        if not path.is_absolute():
            path = self.root_dir / path
            
        logger.info(f"Loading raw dataset from {path}")
        if not path.exists():
            error_msg = f"Dataset not found at {path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
            
        try:
            df = pd.read_csv(path)
            logger.info(f"Successfully loaded dataset with shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise e

    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans column names by lowercasing, replacing spaces/slashes with underscores,
        and mapping them to standard variables.
        Also lowercases and strips whitespace for categorical text cells.
        """
        df = df.copy()
        
        # Standard Kaggle Column Mapping
        column_mapping = {
            'gender': 'gender',
            'race/ethnicity': 'race_ethnicity',
            'parental level of education': 'parental_education',
            'lunch': 'lunch',
            'test preparation course': 'test_preparation_course',
            'math score': 'math_score',
            'reading score': 'reading_score',
            'writing score': 'writing_score'
        }
        
        # In case the columns have leading/trailing spaces or capitalizations
        cleaned_cols = {col: col.strip().lower() for col in df.columns}
        df = df.rename(columns=cleaned_cols)
        
        # Now map to canonical names
        df = df.rename(columns=column_mapping)
        
        # Standardize categorical cell values to lowercase
        for col in self.categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
                
        logger.info("Column names and categorical data cell values standardized.")
        return df

    def handle_missing_and_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans dataframe by checking/filling missing values and removing duplicates.
        """
        df = df.copy()
        
        # Check and handle duplicates
        duplicates_count = df.duplicated().sum()
        if duplicates_count > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            logger.info(f"Removed {duplicates_count} duplicate records.")
        else:
            logger.info("No duplicate records found.")

        # Check and handle missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        if total_missing > 0:
            logger.warning(f"Found {total_missing} missing values. Performing imputation...")
            for col in df.columns:
                if df[col].isnull().sum() > 0:
                    if col in self.numerical_cols:
                        median_val = df[col].median()
                        df[col] = df[col].fillna(median_val)
                        logger.info(f"Imputed numerical column '{col}' with median: {median_val}")
                    else:
                        mode_val = df[col].mode()[0]
                        df[col] = df[col].fillna(mode_val)
                        logger.info(f"Imputed categorical column '{col}' with mode: {mode_val}")
        else:
            logger.info("No missing values found.")
            
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies logical features for student grading:
        1. overall_score = average of math, reading, and writing scores.
        2. pass_status = PASS (1) if math, reading, AND writing are all >= 40, else FAIL (0).
        3. grade = A+, A, B, C, D, E, F based on overall_score and passing criteria.
        """
        df = df.copy()
        logger.info("Applying feature engineering rules...")
        
        # Calculate overall score
        df['overall_score'] = df[self.numerical_cols].mean(axis=1)
        
        # Determine Pass/Fail Status (threshold >= 40 in all three subjects)
        # Standard educational rule: passing requires passing all individual subjects
        df['pass_status'] = np.where(
            (df['math_score'] >= 40) & 
            (df['reading_score'] >= 40) & 
            (df['writing_score'] >= 40),
            1, 0
        )
        
        # Define grading function
        def calculate_grade(row):
            if row['pass_status'] == 0:
                return 'F'
            score = row['overall_score']
            if score >= 90:
                return 'A+'
            elif score >= 80:
                return 'A'
            elif score >= 70:
                return 'B'
            elif score >= 60:
                return 'C'
            elif score >= 50:
                return 'D'
            elif score >= 40:
                return 'E'
            else:
                return 'F'

        df['grade'] = df.apply(calculate_grade, axis=1)
        
        logger.info(f"Feature engineering complete. Pass rate: {df['pass_status'].mean()*100:.2f}%")
        return df

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Cleans data, engineers features, fits encoders and scaler, transforms data,
        saves preprocessing artifacts, and returns features (X) and target (y).
        """
        df_cleaned = self.clean_column_names(df)
        df_cleaned = self.handle_missing_and_duplicates(df_cleaned)
        df_engineered = self.engineer_features(df_cleaned)
        
        # Separate features (X) and target (y)
        # Note: We exclude overall_score, grade, and pass_status from X because they directly leak the target
        X = df_engineered[self.categorical_cols + self.numerical_cols].copy()
        y = df_engineered[self.target_col].copy()
        
        logger.info("Fitting and transforming categorical columns using LabelEncoder...")
        # Fit Label Encoders
        for col in self.categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
            logger.info(f"Encoded '{col}' values: {list(le.classes_)}")

        logger.info("Fitting and scaling numerical columns using StandardScaler...")
        # Fit Scaler
        X[self.numerical_cols] = self.scaler.fit_transform(X[self.numerical_cols])
        
        # Save preprocessing artifacts
        self.save_preprocessing_assets()
        
        # Combine back into a dataframe for returned features
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms unseen data using the fitted and saved label encoders and scaler.
        """
        # Ensure preprocessing assets are loaded if they are empty
        if not self.label_encoders or not self.scaler:
            self.load_preprocessing_assets()
            
        df_cleaned = self.clean_column_names(df)
        
        # Separate feature columns
        X = df_cleaned[self.categorical_cols + self.numerical_cols].copy()
        
        # Encode categorical variables
        for col in self.categorical_cols:
            if col not in self.label_encoders:
                error_msg = f"Label Encoder for column '{col}' not fitted!"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            le = self.label_encoders[col]
            
            # Handle unseen categories gracefully (map to first class if unseen)
            def safe_transform(val):
                if val in le.classes_:
                    return le.transform([val])[0]
                else:
                    logger.warning(f"Unseen category '{val}' in column '{col}'. Defaulting to '{le.classes_[0]}'.")
                    return le.transform([le.classes_[0]])[0]
            
            X[col] = X[col].apply(safe_transform)

        # Scale numerical variables
        X[self.numerical_cols] = self.scaler.transform(X[self.numerical_cols])
        
        return X

    def save_preprocessing_assets(self):
        """
        Serializes and saves label encoders and scaler to disk.
        """
        encoder_path = self.saved_model_dir / "label_encoders.pkl"
        scaler_path = self.saved_model_dir / "scaler.pkl"
        
        logger.info(f"Saving label encoders to {encoder_path}")
        joblib.dump(self.label_encoders, encoder_path)
        
        logger.info(f"Saving standard scaler to {scaler_path}")
        joblib.dump(self.scaler, scaler_path)

    def load_preprocessing_assets(self):
        """
        Loads serialized label encoders and scaler from disk.
        """
        encoder_path = self.saved_model_dir / "label_encoders.pkl"
        scaler_path = self.saved_model_dir / "scaler.pkl"
        
        if not encoder_path.exists() or not scaler_path.exists():
            error_msg = "Preprocessing assets not found on disk. Run fit_transform first!"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
            
        logger.info(f"Loading label encoders from {encoder_path}")
        self.label_encoders = joblib.load(encoder_path)
        
        logger.info(f"Loading standard scaler from {scaler_path}")
        self.scaler = joblib.load(scaler_path)

if __name__ == "__main__":
    # Test Preprocessing execution
    try:
        preprocessor = StudentDataPreprocessor()
        raw_df = preprocessor.load_data("dataset/StudentsPerformance.csv")
        X, y = preprocessor.fit_transform(raw_df)
        print("\n=== Preprocessed Features Head ===")
        print(X.head())
        print("\n=== Target Pass/Fail Distribution ===")
        print(y.value_counts())
    except Exception as e:
        logger.exception("Pre-processing script failed.")
