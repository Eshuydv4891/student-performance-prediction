"""
Prediction Inference Module - Student Performance Prediction System
--------------------------------------------------------------------
This script defines the StudentPredictor class which provides:
1. Loading mechanism for model and preprocessing configurations.
2. Validation of user inputs (demographic values & test scores).
3. Single prediction pipeline (calculating pass/fail outcomes, probabilities, and confidence levels).
4. Batch prediction pipeline (handling custom uploaded DataFrames and outputting detailed columns).

Author: Advanced Agentic Coding Assistant
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Union

# Setup logger
from utils import get_logger
logger = get_logger("Predictor")

class StudentPredictor:
    """
    Handles loading saved assets and performing inferences.
    """
    def __init__(self, saved_model_dir: str = "saved_model"):
        self.root_dir = Path(__file__).resolve().parent.parent
        self.saved_model_dir = self.root_dir / saved_model_dir
        
        self.model_path = self.saved_model_dir / "model.pkl"
        
        self.model = None
        self.preprocessor = None
        
        # Load assets on initialization
        self.load_assets()

    def load_assets(self):
        """
        Loads the trained model and imports/initializes preprocessor.
        """
        logger.info("Loading inference assets...")
        if not self.model_path.exists():
            error_msg = f"Trained model not found at {self.model_path}. Train the model first."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
            
        try:
            self.model = joblib.load(self.model_path)
            
            # Import preprocessing inside method to avoid dependency issues
            from preprocessing import StudentDataPreprocessor
            self.preprocessor = StudentDataPreprocessor()
            self.preprocessor.load_preprocessing_assets()
            
            logger.info("Inference assets loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading prediction assets: {str(e)}")
            raise e

    def validate_inputs(self, student_data: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validates that demographic categories and scores are within valid domains.
        """
        required_keys = [
            'gender', 'race_ethnicity', 'parental_education', 
            'lunch', 'test_preparation_course',
            'math_score', 'reading_score', 'writing_score'
        ]
        
        # Check missing fields
        for key in required_keys:
            if key not in student_data:
                return False, f"Missing required key: {key}"
                
        # Validate scores ranges
        score_keys = ['math_score', 'reading_score', 'writing_score']
        for col in score_keys:
            try:
                score = float(student_data[col])
                if not (0 <= score <= 100):
                    return False, f"Score for {col} must be between 0 and 100. Received: {score}"
            except ValueError:
                return False, f"Score for {col} must be a number. Received: {student_data[col]}"
                
        # Validate categorical domains (check against preprocessor label encoders classes)
        validations = {
            'gender': ['female', 'male'],
            'race_ethnicity': ['group a', 'group b', 'group c', 'group d', 'group e'],
            'lunch': ['standard', 'free/reduced'],
            'test_preparation_course': ['none', 'completed'],
            'parental_education': [
                "some high school", "high school", "some college", 
                "associate's degree", "bachelor's degree", "master's degree"
            ]
        }
        
        for cat_col, valid_values in validations.items():
            val = str(student_data[cat_col]).strip().lower()
            if val not in valid_values:
                # Log warning but allow proceeding since safe_transform handles it
                logger.warning(f"Feature '{cat_col}' received unexpected value: '{val}'. Target mapping will default.")
                
        return True, "Success"

    def predict_single(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predicts whether a single student will PASS/FAIL.
        Returns prediction label, probability, and confidence score.
        """
        # Validate input format
        is_valid, msg = self.validate_inputs(student_data)
        if not is_valid:
            error_msg = f"Input validation failed: {msg}"
            logger.error(error_msg)
            raise ValueError(error_msg)
            
        # Clean formatting
        cleaned_data = {
            'gender': str(student_data['gender']).strip().lower(),
            'race_ethnicity': str(student_data['race_ethnicity']).strip().lower(),
            'parental_education': str(student_data['parental_education']).strip().lower(),
            'lunch': str(student_data['lunch']).strip().lower(),
            'test_preparation_course': str(student_data['test_preparation_course']).strip().lower(),
            'math_score': float(student_data['math_score']),
            'reading_score': float(student_data['reading_score']),
            'writing_score': float(student_data['writing_score'])
        }
        
        # Create single row DataFrame
        input_df = pd.DataFrame([cleaned_data])
        
        # Preprocess features
        X = self.preprocessor.transform(input_df)
        
        # Predict outcome
        pred = int(self.model.predict(X)[0])
        
        # Get probability
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            prob_pass = probs[1]
            prob_fail = probs[0]
            
            # Confidence represents the model's certainty in its output
            confidence = prob_pass if pred == 1 else prob_fail
        else:
            prob_pass = 1.0 if pred == 1 else 0.0
            confidence = 1.0
            
        result = {
            "prediction": "PASS" if pred == 1 else "FAIL",
            "prediction_code": pred,
            "pass_probability": prob_pass,
            "confidence_percentage": confidence * 100.0,
            "overall_score": input_df[['math_score', 'reading_score', 'writing_score']].mean(axis=1)[0]
        }
        
        return result

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes prediction on an uploaded DataFrame.
        Returns original DataFrame appended with prediction results.
        """
        logger.info(f"Running batch prediction on {len(df)} records...")
        
        # Align column names to preprocessor format
        df_aligned = self.preprocessor.clean_column_names(df)
        
        # Keep track of records that fail schema validation
        required_cols = [
            'gender', 'race_ethnicity', 'parental_education', 
            'lunch', 'test_preparation_course',
            'math_score', 'reading_score', 'writing_score'
        ]
        
        for col in required_cols:
            if col not in df_aligned.columns:
                error_msg = f"Batch CSV upload missing required column: {col}"
                logger.error(error_msg)
                raise KeyError(error_msg)

        # Preprocess
        X = self.preprocessor.transform(df_aligned)
        
        # Predict
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X) if hasattr(self.model, "predict_proba") else None
        
        results_df = df.copy()
        
        # Add labels
        results_df['Predicted_Status'] = np.where(preds == 1, 'PASS', 'FAIL')
        
        if probs is not None:
            results_df['Pass_Probability'] = probs[:, 1]
            results_df['Confidence_Percentage'] = np.where(preds == 1, probs[:, 1], probs[:, 0]) * 100.0
        else:
            results_df['Pass_Probability'] = np.where(preds == 1, 1.0, 0.0)
            results_df['Confidence_Percentage'] = 100.0
            
        # Add overall score for analysis
        results_df['Overall_Score'] = df_aligned[['math_score', 'reading_score', 'writing_score']].mean(axis=1)
        
        logger.info("Batch prediction complete.")
        return results_df

if __name__ == "__main__":
    # Test Predictor class
    try:
        predictor = StudentPredictor()
        test_student = {
            'gender': 'female',
            'race_ethnicity': 'group B',
            'parental_education': "some high school",
            'lunch': 'standard',
            'test_preparation_course': 'completed',
            'math_score': 72.0,
            'reading_score': 78.0,
            'writing_score': 82.0
        }
        res = predictor.predict_single(test_student)
        print("\n=== Single Student Prediction Outcome ===")
        print(res)
    except Exception as e:
        logger.exception("Prediction module test run failed.")
