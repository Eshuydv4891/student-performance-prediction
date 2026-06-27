"""
Streamlit Web Dashboard - Student Performance Prediction System
--------------------------------------------------------------
This script serves as the main web interface for the predictive system.
It features:
1. Single Prediction input forms with validation and download of receipt.
2. Batch CSV prediction uploads with statistical analysis and file export.
3. Model comparison visualization (Confusion matrix, feature importance, metrics).
4. Predictor session history with reset buttons.
5. High-fidelity visual styling using custom HTML templates, badges, and progress meters.

Author: Advanced Agentic Coding Assistant
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

# Add src/ folder to Python path to import modules cleanly
root_path = Path(__file__).resolve().parent
sys.path.append(str(root_path / "src"))

try:
    from predict import StudentPredictor
    from utils import get_logger
except ImportError as e:
    st.error(f"Failed to import core modules. Ensure src/ folder contains predict.py and utils.py. Error: {e}")
    sys.exit(1)

# Configure Streamlit page layout and design
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom css for premium aesthetics and glassmorphism styling
st.markdown("""
<style>
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1f4068, #16a085);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    .card {
        background: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(0, 0, 0, 0.1);
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 1.5rem;
    }
    .pass-badge {
        background-color: #2ecc71;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.2rem;
        display: inline-block;
        text-align: center;
        box-shadow: 0 4px 10px rgba(46, 204, 113, 0.3);
    }
    .fail-badge {
        background-color: #e74c3c;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.2rem;
        display: inline-block;
        text-align: center;
        box-shadow: 0 4px 10px rgba(231, 76, 60, 0.3);
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        text-align: center;
        font-size: 0.8rem;
        color: #95a5a6;
        padding: 10px 0;
        background-color: white;
        border-top: 1px solid #e0e0e0;
        z-index: 100;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Predictor
@st.cache_resource
def load_predictor():
    try:
        return StudentPredictor()
    except Exception as e:
        st.error(f"Error loading machine learning assets. Make sure you run model training first! Error Details: {e}")
        return None

predictor = load_predictor()

# Session State for prediction history
if 'history' not in st.session_state:
    st.session_state['history'] = []

# --- SIDEBAR COMPONENT ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135810.png", width=90)
    st.markdown("### 🎓 Student Performance Prediction System")
    st.markdown("---")
    
    st.markdown("#### **🧑‍💻 Developer Information**")
    st.write("**Name:** Arvind Kumar")
    st.write("**Program:** MCA Final Year")
    st.write("**Roll Number:** 2024-MCA-089")
    st.write("**Institution:** Department of Computer Applications")
    
    st.markdown("#### **📚 Project Scope**")
    st.caption("A supervised Machine Learning implementation predicting Course Outcomes (PASS/FAIL) based on demographic attributes and score tracking. Built as a Minor Project matching MCA guidelines.")
    
    st.markdown("#### **📊 Dataset Summary**")
    st.caption("- Size: 1,000 student records")
    st.caption("- Numerical attributes: 3 scores")
    st.caption("- Categorical attributes: 5 demographics")
    st.caption("- Target criteria: Pass >= 40 in Math, Reading, AND Writing")
    
    st.markdown("---")
    st.markdown("🎓 *Final Year MCA Minor Project*")

# --- MAIN DASHBOARD APP ---
st.markdown('<div class="main-title">Student Performance Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Leveraging Random Forest classification ensembles for academic risk prediction and data-driven interventions.</div>', unsafe_allow_html=True)

if predictor is None:
    st.warning("⚠️ Application assets missing. Please run the model training pipeline (`python src/train_model.py`) to generate `model.pkl`, label encoders, and evaluation charts first.")
else:
    # Setup tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Single-Student Prediction", 
        "📁 Batch CSV Prediction", 
        "📊 Model Performance Dashboard", 
        "📜 Prediction History & Logs"
    ])

    # --- TAB 1: SINGLE PREDICTION ---
    with tab1:
        st.subheader("Predict Student Examination Outcomes")
        st.write("Enter socio-demographic indicators and scores to test predicting a student pass or fail status.")
        
        # Grid layout for inputs
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### **Socio-Demographic Features**")
            gender = st.selectbox("Gender 🧑‍🤝‍🧑", ["Female", "Male"])
            race = st.selectbox("Race/Ethnicity 🌍", ["Group A", "Group B", "Group C", "Group D", "Group E"])
            parent_edu = st.selectbox(
                "Parental level of education 🏫",
                ["some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"]
            )
            lunch = st.selectbox("Lunch category 🍱", ["Standard", "Free/Reduced"])
            test_prep = st.selectbox("Test Preparation Course 📝", ["None", "Completed"])
            
        with col2:
            st.markdown("##### **Subject Scores (0-100)**")
            math_score = st.slider("Math score 📐", min_value=0, max_value=100, value=65, step=1)
            reading_score = st.slider("Reading score 📖", min_value=0, max_value=100, value=68, step=1)
            writing_score = st.slider("Writing score ✏️", min_value=0, max_value=100, value=67, step=1)
            
            # Simple score display
            avg_score = (math_score + reading_score + writing_score) / 3
            st.info(f"Average Subject Score: **{avg_score:.2f}**")

        st.write("")
        predict_btn = st.button("🔮 Run Model Prediction", type="primary", use_container_width=True)
        
        if predict_btn:
            # Map values to lowercase to match preprocessing configurations
            student_payload = {
                'gender': gender.lower(),
                'race_ethnicity': race.lower(),
                'parental_education': parent_edu,
                'lunch': lunch.lower().replace('/', '/'),
                'test_preparation_course': test_prep.lower(),
                'math_score': float(math_score),
                'reading_score': float(reading_score),
                'writing_score': float(writing_score)
            }
            
            # Run prediction
            with st.spinner("Processing features and executing classifier..."):
                try:
                    result = predictor.predict_single(student_payload)
                    
                    st.markdown("---")
                    st.subheader("Prediction Outputs")
                    
                    res_col1, res_col2 = st.columns([1, 2])
                    
                    with res_col1:
                        if result["prediction"] == "PASS":
                            st.markdown('<div class="pass-badge">🟢 RESULT: PASS</div>', unsafe_allow_html=True)
                            st.balloons()
                        else:
                            st.markdown('<div class="fail-badge">🔴 RESULT: FAIL</div>', unsafe_allow_html=True)
                            
                        st.write("")
                        st.metric("Confidence Level", f"{result['confidence_percentage']:.2f}%")
                        
                    with res_col2:
                        st.markdown("##### **Prediction Probability Distributions**")
                        # Visual progress bar for prediction confidence
                        prob_val = float(result["pass_probability"])
                        st.write("Pass Probability:")
                        st.progress(prob_val)
                        st.write(f"Fail Probability: {1.0 - prob_val:.4f}")
                        
                        st.markdown(f"""
                        > **Academic Grading Rules:** 
                        > Student must score **>= 40** in Mathematics, Reading, and Writing to obtain a passing mark.
                        > - Math Input Score: `{math_score}`
                        > - Reading Input Score: `{reading_score}`
                        > - Writing Input Score: `{writing_score}`
                        """)
                    
                    # Store to history
                    record = {
                        "Time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Gender": gender,
                        "Race/Ethnicity": race,
                        "Parent Education": parent_edu,
                        "Lunch": lunch,
                        "Test Prep": test_prep,
                        "Math": math_score,
                        "Reading": reading_score,
                        "Writing": writing_score,
                        "Avg Score": round(avg_score, 2),
                        "Outcome": result["prediction"],
                        "Confidence %": round(result["confidence_percentage"], 2)
                    }
                    st.session_state['history'].append(record)
                    
                    # Download prediction receipt
                    receipt_json = json.dumps(record, indent=4)
                    st.download_button(
                        label="📥 Download Prediction Receipt",
                        data=receipt_json,
                        file_name=f"prediction_receipt_{record['Time'].replace(':', '-')}.json",
                        mime="application/json"
                    )
                    
                except Exception as ex:
                    st.error(f"Inference error occurred: {ex}")

    # --- TAB 2: BATCH CSV PREDICTION ---
    with tab2:
        st.subheader("Batch Student Inferences via CSV Uploader")
        st.write("Upload a CSV file containing student demographics and marks to evaluate them in bulk.")
        
        st.markdown("""
        **Expected CSV Columns Name (Case-insensitive):**
        `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `math score`, `reading score`, `writing score`
        """)
        
        uploaded_file = st.file_uploader("Choose a student performance CSV file", type=["csv"])
        
        if uploaded_file is not None:
            try:
                raw_upload_df = pd.read_csv(uploaded_file)
                st.markdown("##### **Uploaded Raw Sample (First 5 Rows)**")
                st.dataframe(raw_upload_df.head(), use_container_width=True)
                
                run_batch_btn = st.button("📁 Run Batch Predictions", type="primary")
                
                if run_batch_btn:
                    with st.spinner("Processing batch file and running scaling/model inference..."):
                        batch_res_df = predictor.predict_batch(raw_upload_df)
                        
                        st.markdown("---")
                        st.subheader("Batch Prediction Results")
                        
                        # Layout summaries
                        b_col1, b_col2, b_col3 = st.columns(3)
                        total_rows = len(batch_res_df)
                        passed_rows = (batch_res_df['Predicted_Status'] == 'PASS').sum()
                        failed_rows = total_rows - passed_rows
                        pass_rate = (passed_rows / total_rows) * 100.0
                        
                        b_col1.metric("Total Uploaded Students", f"{total_rows}")
                        b_col2.metric("Predicted Pass Rate", f"{pass_rate:.2f}%", delta=f"{passed_rows} Students")
                        b_col3.metric("Predicted Fail Rate", f"{100.0 - pass_rate:.2f}%", delta=f"-{failed_rows} Students", delta_color="inverse")
                        
                        # Dataframe with predictions
                        st.dataframe(batch_res_df, use_container_width=True)
                        
                        # Downloader
                        csv_output = batch_res_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Processed CSV Predictions",
                            data=csv_output,
                            file_name="student_predictions_batch_output.csv",
                            mime="text/csv"
                        )
                        
                        # Small interactive distribution chart of batch predictions
                        st.markdown("##### **Batch Outcome Distributions**")
                        fig_b, ax_b = plt.subplots(figsize=(6, 2))
                        counts = batch_res_df['Predicted_Status'].value_counts()
                        sns.barplot(x=counts.index, y=counts.values, ax=ax_b, palette=['#2ecc71', '#e74c3c'])
                        ax_b.set_ylabel("Count")
                        ax_b.set_title("Predicted Outcomes (Pass vs Fail)")
                        st.pyplot(fig_b)
                        
            except Exception as batch_ex:
                st.error(f"Error processing CSV batch upload: {batch_ex}")

    # --- TAB 3: MODEL PERFORMANCE DASHBOARD ---
    with tab3:
        st.subheader("Model Comparison & Performance Diagnostics")
        st.write("Review the evaluation metrics, accuracy charts, feature importances, and confusion matrices generated during training.")
        
        # Load metrics CSV
        metrics_csv_path = Path("saved_model/model_metrics.csv")
        if metrics_csv_path.exists():
            st.markdown("##### **Model Metrics Summary Table**")
            metrics_df = pd.read_csv(metrics_csv_path, index_col=0)
            st.table(metrics_df)
        
        # Columns layout for training graphs
        g_col1, g_col2 = st.columns(2)
        
        with g_col1:
            st.markdown("##### **Model Accuracy and F1-Score Comparisons**")
            acc_chart_path = Path("graphs/accuracy_chart.png")
            if acc_chart_path.exists():
                st.image(str(acc_chart_path), caption="Accuracy and F1-Score Chart comparison", use_column_width=True)
            else:
                st.caption("Accuracy Comparison graph missing. Run training pipeline.")

            st.markdown("##### **Receiver Operating Characteristic (ROC) Curves**")
            roc_chart_path = Path("graphs/roc_curve.png")
            if roc_chart_path.exists():
                st.image(str(roc_chart_path), caption="ROC Curves comparison across algorithms", use_column_width=True)
            else:
                st.caption("ROC Curve comparison graph missing.")

        with g_col2:
            st.markdown("##### **Best Model Confusion Matrix**")
            cm_chart_path = Path("graphs/confusion_matrix.png")
            if cm_chart_path.exists():
                st.image(str(cm_chart_path), caption="Confusion Matrix indicating target classification hits/misses", use_column_width=True)
            else:
                st.caption("Confusion Matrix graph missing.")

            st.markdown("##### **Feature Importances (Random Forest Ensemble)**")
            fi_chart_path = Path("graphs/feature_importance.png")
            if fi_chart_path.exists():
                st.image(str(fi_chart_path), caption="Feature importance relative weights mapping", use_column_width=True)
            else:
                st.caption("Feature Importance graph missing.")

    # --- TAB 4: PREDICTION HISTORY & LOGS ---
    with tab4:
        st.subheader("Session Inference Log History")
        st.write("Tracks all single predictions executed in the current session.")
        
        if not st.session_state['history']:
            st.info("No predictions executed yet in this session. Run predictions in Tab 1 to fill logs.")
        else:
            history_df = pd.DataFrame(st.session_state['history'])
            st.dataframe(history_df, use_container_width=True)
            
            # Export and Reset
            col_h1, col_h2 = st.columns(2)
            with col_h1:
                hist_csv = history_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Session Logs as CSV",
                    data=hist_csv,
                    file_name="student_prediction_history_logs.csv",
                    mime="text/csv"
                )
            with col_h2:
                reset_history = st.button("🗑️ Clear Session History Log", use_container_width=True)
                if reset_history:
                    st.session_state['history'] = []
                    st.rerun()

# --- FOOTER ---
st.markdown("""
<div class="footer">
    🎓 Student Performance Prediction System | Final Year MCA Minor Project | Developed by Arvind Kumar (Roll No: 2024-MCA-089)
</div>
""", unsafe_allow_html=True)
