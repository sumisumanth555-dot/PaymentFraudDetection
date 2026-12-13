🛡️ FraudShield
### Intelligent Digital Payment Fraud Risk Detection Using Hybrid AI

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-ANN-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Soft%20Computing-Fuzzy%20Logic-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Database-SQLite-blue?style=for-the-badge&logo=sqlite&logoColor=white" />
</p>

<p align="center">
  <strong>A hybrid AI-powered prototype that analyzes digital payment transactions and identifies potentially suspicious financial activity.</strong>
</p>

---

## 🚀 Overview

**FraudShield** is a smart digital payment fraud risk detection system developed using Soft Computing techniques.

It combines an **Artificial Neural Network (ANN)** with **Fuzzy Logic** to evaluate transaction patterns, estimate fraud probability, and calculate an overall risk score.

The application provides an interactive financial monitoring dashboard where users can analyze individual transactions, process CSV files in bulk, monitor suspicious activities, and explore transaction analytics.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 ANN Prediction | Predicts potential fraud using a trained neural network. |
| 🔍 Fuzzy Risk Assessment | Evaluates transaction risk using fuzzy rules. |
| ⚡ Hybrid Detection | Combines ANN output with amount and behavioral risk indicators. |
| 💳 Transaction Analysis | Analyze individual digital payment transactions. |
| 📂 Bulk CSV Analysis | Upload and analyze multiple transactions together. |
| 🚨 Fraud Monitoring | Monitor transactions classified into different risk categories. |
| 📊 Analytics Dashboard | Visualize transaction statistics and model performance. |
| 🗄️ Transaction History | Store, retrieve, filter, and export analyzed transactions. |
| 💾 SQLite Database | Persist transaction analysis results locally. |
| 📥 CSV Export | Download bulk analysis results for further examination. |

## 🧠 How FraudShield Works

FraudShield uses a hybrid approach consisting of two Soft Computing techniques.

### 1. Artificial Neural Network (ANN)

The ANN model analyzes transaction-related features and estimates the probability of fraud.

### 2. Fuzzy Logic

The fuzzy inference system evaluates three indicators:

- ANN fraud probability
- Transaction amount risk
- Transaction behavior risk

It applies fuzzy membership functions and rule-based reasoning to calculate an overall risk score.

### 3. Hybrid Risk Assessment

The final system combines the ANN prediction and fuzzy assessment to classify transactions into risk categories.

```mermaid
flowchart TD
    A[Transaction Input] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Trained ANN Model]
    D --> E[Fraud Probability]
    C --> F[Amount Risk]
    C --> G[Behavior Risk]
    E --> H[Fuzzy Logic System]
    F --> H
    G --> H
    H --> I[Hybrid Risk Score]
    I --> J[Risk Classification]
    J --> K[Dashboard and Database]
```

## 📊 Model Performance

The ANN model was evaluated using a separate test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 99.92% |
| Precision | 83.33% |
| Recall | 44.30% |
| F1-Score | 57.85% |
| ROC-AUC | 0.991 |
| PR-AUC | 0.5738 |

**Note:** The dataset is highly imbalanced, so accuracy alone does not represent fraud detection quality. Precision, recall, F1-score and PR-AUC are also important when evaluating the model.

## 🖥️ Application Modules

| Module | Purpose |
|---|---|
| 🏠 Main Dashboard | Displays transaction statistics and risk distribution. |
| 💳 Transaction Analysis | Performs individual transaction risk assessment. |
| 📂 Bulk Analysis | Processes multiple transactions using CSV upload. |
| 🚨 Fraud Monitoring | Displays potentially suspicious transactions. |
| 📈 Analytics | Presents model performance and transaction visualizations. |
| 📜 Transaction History | Retrieves previously analyzed transactions. |

## 🛠️ Technology Stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Scikit-learn | ANN model and machine learning |
| Scikit-fuzzy | Fuzzy logic implementation |
| Pandas & NumPy | Data processing |
| Plotly | Interactive charts |
| SQLite | Local database |
| Joblib | Saving and loading trained models |
| PaySim Dataset | Synthetic mobile-money transaction data |

## 📁 Project Structure

```text
PaymentFraudDetection/
│
├── app.py
├── requirements.txt
│
├── assets/
│
├── dataset/
│   └── paysim.csv
│
├── models/
│   ├── train_model.py
│   └── fuzzy_model.py
│
├── modules/
│   ├── check_dataset.py
│   ├── preprocessing.py
│   └── hybrid_prediction.py
│
├── pages/
│   ├── 1_Transaction_Analysis.py
│   ├── 2_Bulk_Analysis.py
│   ├── 3_Fraud_Monitoring.py
│   ├── 4_Analytics.py
│   └── 5_Transaction_History.py
│
├── database/
│   ├── db.py
│   ├── test_database.py
│   └── fraudshield.db
│
├── saved_models/
│   ├── ann_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── threshold.pkl
│
└── .streamlit/
    └── config.toml
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip package manager
- Visual Studio Code or another Python editor

### Step 1 — Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2 — Open the Project Folder

```bash
cd PaymentFraudDetection
```

### Step 3 — Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4 — Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6 — Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📂 Dataset Information

FraudShield uses the **PaySim synthetic mobile-money transaction dataset** for model development and testing.

The dataset contains transaction details such as:

- Transaction type
- Transaction amount
- Sender and receiver balances
- Transaction step
- Fraud labels

The dataset is used for academic experimentation and model evaluation. It does not represent live banking or UPI transaction data.

## 🔐 Important Limitations

- The system is an academic prototype and decision-support tool.
- The dataset contains synthetic transactions.
- Risk scores are not guaranteed fraud probabilities.
- A high-risk classification does not prove that a transaction is fraudulent.
- Real financial deployment would require further validation, security testing, and evaluation using representative real-world data.

## 🔮 Future Enhancements

- Real-time transaction stream integration.
- More advanced behavioral anomaly detection.
- Improved fraud recall and model evaluation.
- Cloud database integration.
- Authentication and role-based access.
- Deployment as an online fraud monitoring platform.

## 🎓 Project Information

| Detail | Information |
|---|---|
| Project Name | FraudShield |
| Project Domain | Soft Computing / Financial Technology |
| Project Type | Academic Project |
| Programming Language | Python |
| Main Techniques | Artificial Neural Network and Fuzzy Logic |
| Interface | Streamlit |
| Database | SQLite |

---

<p align="center">
  <strong>🛡️ FraudShield — Making Digital Payments Smarter and Safer.</strong>
</p>

<p align="center">
  Built with Python, Machine Learning and Soft Computing.
</p>