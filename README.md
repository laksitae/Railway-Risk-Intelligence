# 🚆 Railway Infrastructure Risk Prediction and Prioritization

### Deterioration-Aware Predictive Risk Assessment and Intelligent Maintenance Prioritization Framework for Railway Track Infrastructure

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)
![Status](https://img.shields.io/badge/Status-Academic%20Project-success) 

## 📌 Project Overview

Railway track infrastructure requires continuous monitoring and timely maintenance to maintain operational reliability and infrastructure condition.

This project develops a machine learning-based framework for assessing railway track deterioration, classifying infrastructure risk, detecting anomalies, and prioritizing maintenance activities.

The system integrates predictive modelling, explainable AI, risk scoring, anomaly detection, and budget-constrained maintenance optimization into a unified analytical platform.

**Note:** This is an academic demonstration using synthetically generated data. It is not validated for real railway safety decisions.

## 🎯 Project Objectives

- Predict railway track deterioration using machine learning.
- Classify infrastructure into Low, Medium, High, and Critical risk categories.
- Calculate an integrated infrastructure risk score.
- Identify statistically unusual infrastructure records using anomaly detection.
- Explain model predictions using SHAP.
- Generate an intelligent maintenance priority list.
- Optimize maintenance selection under a predefined budget.
- Visualize analytical results through an interactive dashboard.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Explainable AI | SHAP |
| Anomaly Detection | Isolation Forest |
| Dashboard | Streamlit |
| Database | SQLite |
| Model Storage | Joblib, Pickle |

## 🏗️ System Architecture

1. **Data Generation:** Generate a synthetic railway infrastructure dataset.
2. **Data Preprocessing:** Clean and prepare the dataset.
3. **Feature Engineering:** Create additional features representing infrastructure and maintenance conditions.
4. **Deterioration Prediction:** Predict deterioration scores using Random Forest and XGBoost.
5. **Risk Classification:** Classify railway track records into four risk categories.
6. **Risk Scoring:** Calculate an integrated risk score.
7. **Anomaly Detection:** Identify statistically unusual records using Isolation Forest.
8. **Explainable AI:** Analyze model feature contributions using SHAP.
9. **Maintenance Prioritization:** Rank infrastructure records based on calculated priority scores.
10. **Optimization:** Select maintenance records under an illustrative budget constraint.
11. **Database Integration:** Store generated analytical records using SQLite.
12. **Dashboard:** Present results through an interactive Streamlit application.

## 🤖 Machine Learning Models

| Task | Algorithm |
|---|---|
| Deterioration Prediction | Random Forest Regressor |
| Deterioration Prediction | XGBoost Regressor |
| Risk Classification | Random Forest Classifier |
| Risk Classification | XGBoost Classifier |
| Anomaly Detection | Isolation Forest |

## 📊 Model Performance

### Deterioration Prediction

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Random Forest | 4.72 | 5.89 | 0.8263 |
| XGBoost | 4.25 | 5.30 | 0.8596 |

XGBoost achieved the better results on the synthetic held-out test dataset.

### Risk Classification

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Random Forest | 77.4% | 62.79% | 0.6377 |
| XGBoost | 78.8% | 66.94% | 0.6871 |

XGBoost achieved better overall classification performance in this experiment.

**Evaluation note:** These metrics measure performance on synthetic data generated using project-specific assumptions. They do not establish real-world railway infrastructure prediction accuracy.

## 🔍 Explainable AI Using SHAP

SHAP (SHapley Additive exPlanations) is used to understand the contribution of input features to model predictions.

Top features identified in the deterioration model:

1. Infrastructure Condition
2. Maintenance Gap
3. Traffic Maintenance Pressure
4. Axle Load
5. Age-Traffic Interaction

SHAP importance represents feature contribution magnitude and does not establish causation.

## 🚨 Risk Categories

The system classifies infrastructure records into four categories:

| Risk Category | Description |
|---|---|
| Low | Lower predicted risk |
| Medium | Moderate predicted risk |
| High | Elevated predicted risk |
| Critical | Highest predicted risk |

These categories use project-defined thresholds and are not official railway safety classifications.

## 🔧 Maintenance Prioritization

The maintenance prioritization module combines the calculated risk score with an anomaly indicator.

Priority levels:

- Immediate
- Very High
- High
- Planned

The system generates a ranked maintenance list to support analytical comparison of infrastructure records.

## 💰 Maintenance Optimization

A budget-constrained optimization module selects maintenance records based on their priority scores and illustrative maintenance costs.

**Demonstration budget:** ₹5,00,000

The optimization experiment selected 12 records within the specified budget.

The cost values and optimization criteria are assumptions created for academic demonstration, not actual railway maintenance estimates.

## 📁 Project Structure

```text
Railway-Risk-Intelligence/
│
├── config/
│   └── settings.py
│
├── dashboard/
│   └── app.py
│
├── database/
│   ├── database.py
│   └── schema.sql
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── anomaly_detection_model.pkl
│   ├── deterioration_model.pkl
│   └── risk_classification_model.pkl
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   └── generated_reports/
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── deterioration_prediction.py
│   ├── risk_classification.py
│   ├── risk_scoring.py
│   ├── anomaly_detection.py
│   ├── explainability.py
│   ├── prioritization.py
│   └── optimization.py
│
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/laksitae/Railway-Risk-Intelligence.git
```

### 2. Navigate to the Project Directory

```bash
cd Railway-Risk-Intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

**Note:** The repository includes trained model files and generated datasets. The dashboard expects the corresponding project files to be present.

## 📈 Expected Outcomes

- Automated deterioration score prediction.
- Multi-class infrastructure risk classification.
- Statistical anomaly identification.
- Explainable machine learning results.
- Risk-based maintenance prioritization.
- Budget-constrained maintenance planning.
- Interactive analytical dashboard.

## 🔮 Future Enhancements

- Integration with real railway inspection datasets.
- Time-series deterioration forecasting.
- Real-time IoT sensor integration.
- Geospatial railway infrastructure visualization.
- Advanced maintenance optimization algorithms.
- Model monitoring and retraining.
- Integration with validated engineering assessment standards.

## ⚠️ Limitations and Disclaimer

This project uses a synthetically generated dataset containing 5,000 records. The data, risk thresholds, anomaly settings, and maintenance cost assumptions are designed for academic experimentation.

The model results have not been validated using real railway inspection records or operational railway systems. Anomaly detection identifies statistically unusual records, not confirmed infrastructure defects.

This application is intended for educational and research purposes only. It must not be used to make actual railway inspection, maintenance, or safety decisions.

## 👩‍💻 Author

**Laksita E**

Data Science Student  
Vellore Institute of Technology (VIT), Vellore

GitHub: [@laksitae](https://github.com/laksitae)

---

⭐ If you find this project interesting, feel free to explore the repository and its implementation.

**Built with Python, Machine Learning, Explainable AI, and Streamlit.**
