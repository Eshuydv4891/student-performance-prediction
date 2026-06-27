# Student Performance Prediction System 🎓

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Framework Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![Libraries Scikit--Learn](https://img.shields.io/badge/Libraries-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

A COMPLETE, PROFESSIONAL, READY-TO-SUBMIT Machine Learning Minor Project built for Final Year MCA requirements. This system predicts whether a student will **PASS** or **FAIL** based on socio-demographic features and standardized exam scores.

---

## 📂 Folder Structure

```text
Student-Performance-Prediction/
├── dataset/
│   └── StudentsPerformance.csv
├── notebook/
│   └── Student_Performance_Prediction.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   ├── utils.py
│   ├── create_notebook.py
│   └── generate_report.py
├── saved_model/
│   ├── model.pkl
│   ├── label_encoders.pkl
│   └── scaler.pkl
├── reports/
│   └── Project_Report.pdf
├── graphs/
│   ├── heatmap.png
│   ├── pairplot.png
│   ├── histogram.png
│   ├── countplot.png
│   ├── confusion_matrix.png
│   └── accuracy_chart.png
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🎯 Project Objectives

1. **Logical Target Modeling:** Define binary pass/fail outcomes based on standard academic regulations (passing requires score $\ge 40$ in Math, Reading, and Writing individually).
2. **Preprocessing Pipeline:** Structure categorical label-encoders and numerical scale coefficients.
3. **Algorithms Performance Benchmarking:** Benchmark classification models (Logistic Regression, Decision Trees, and Random Forest).
4. **Interactive GUI Dashboard:** Deploy a Streamlit web application supporting single student predictions, batch CSV processing, and history tracking.
5. **IEEE-Style Academic PDF Reporting:** Automate compilation of MCA project documentation.

---

## 📊 Dataset Information

- **Source:** Kaggle "Students Performance in Exams" Dataset
- **URL:** [Kaggle Dataset Link](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
- **Features Included:**
  - `gender` (male, female)
  - `race_ethnicity` (group A, B, C, D, E)
  - `parental_education` (high school, associate's, bachelor's, master's degree, etc.)
  - `lunch` (standard, free/reduced)
  - `test_preparation_course` (none, completed)
  - `math_score` (0-100)
  - `reading_score` (0-100)
  - `writing_score` (0-100)

---

## ✨ Features

- **Double-Handler Logging & Folder Setup:** Scripted directory initialization and data downloading.
- **Interactive EDA Visualization:** Automated correlations mapping, density histograms, and scatter pairplots.
- **Model Comparison Panel:** Compares metrics (Accuracy, Precision, Recall, F1, ROC-AUC) across algorithms.
- **Streamlit Web Application:**
  - *Single Student Prediction*: Displays pass/fail predictions with confidence parameters.
  - *Batch CSV Prediction*: Upload CSV lists of students and download processed outcomes.
  - *Metrics Dashboard*: View matrices and charts in the browser.
  - *History Logs*: Persistent logs of inferences made during the session.
- **IEEE-Style PDF Report Generator:** Compiles a multi-page, formatted technical report detailing results.

---

## 🚀 Installation & How to Run

Follow these instructions to run the project locally.

### 1. Clone or Open Workspace
Ensure your workspace terminal is in the project root:
```bash
cd "Student-Performance-Prediction"
```

### 2. Install Dependencies
Ensure Python 3.12 is installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Initialize Folders and Dataset
Run the utility script to construct folders and automatically download the mirror dataset:
```bash
python src/utils.py
```

### 4. Train Models & Export Charts
Run the training pipeline. This script runs the EDA, compiles the model metrics, saves the best Random Forest model, and exports the evaluation graphs:
```bash
python src/train_model.py
```

### 5. Generate Project Notebook and Report
- Run the notebook creation script:
  ```bash
  python src/create_notebook.py
  ```
- Run the ReportLab script to compile the PDF project report:
  ```bash
  python src/generate_report.py
  ```
The report will be available at [Project_Report.pdf](file:///reports/Project_Report.pdf).

### 6. Run the Streamlit Dashboard
Launch the web interface:
```bash
streamlit run app.py
```
Open the local URL displayed in the terminal (usually `http://localhost:8501`).

---

## 📈 Future Scope

1. **Attendance Correlation:** Integrate student class attendance records to improve prediction accuracy.
2. **Deep Learning Integration:** Implement a multi-layer perceptron (MLP) binary classifier.
3. **Database Integration:** Connect to a school SQL server for real-time data synchronization.

---

## ⚖️ License
This project is licensed under the MIT License - see the LICENSE file for details.
