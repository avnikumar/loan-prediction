<<<<<<< HEAD
# loan-prediction
This project implements a complete end-to-end Machine Learning pipeline to predict whether a loan application should be approved (Y) or rejected (N).
=======
## 📘 Loan Prediction – Machine Learning Project
## 📝 Project Overview

This project implements a complete **end-to-end Machine Learning pipeline** to predict whether a loan application should be **approved (Y)** or **rejected (N)**.

It includes:

- Automated preprocessing pipeline  
- Training with CatBoost, XGBoost, and RandomForest  
- Detailed logs for training & prediction  
- Batch prediction script  
- Experimentation notebook  
- Saved production-ready model artifacts  

---

## 🧱 Project Structure

```
Loan-prediction/
│
├── data/
│   ├── Dataset.csv                # Training dataset
│   ├── test.csv                   # Test dataset for batch prediction
│   └── predictions.csv            # Prediction output
│
├── src/
│   ├── preprocessing_pipeline_catboost.py   # Preprocessing pipeline
│   ├── train_pipeline_catboost.py           # CatBoost training pipeline
│   ├── train_pipeline_XGBoost.py            # XGBoost training pipeline
│   ├── preprocess-bk.py                     # Backup preprocessing script
│   ├── predict.py                           # Batch prediction script
│   └── __init__.py
│
├── model/
│   ├── loan_model_catboost.pkl      # Trained CatBoost model
│   ├── loan_model_XGBoost.pkl       # Trained XGBoost model
│   ├── loan_model_randomforest.pkl  # Trained RandomForest model
│
├── logs/
│   ├── training_catboost.log
│   ├── training_XGBoost.log
│   ├── training_randomforest.log
│   └── prediction.log
│
├── notebooks/
│   └── Loan_Approval_Prediction.ipynb
│
├── catboost_info/                   # CatBoost internal files
│
├── requirements.txt
├── setup.sh
└── README.md
```

---

## 📊 Dataset Information

The model uses the following data files:

- **Dataset.csv** → Training data  
- **test.csv** → Data used for predictions  
- **predictions.csv** → Model output  

### Features include:

| Feature | Description |
|--------|-------------|
| Gender | Male/Female |
| Married | Yes/No |
| Dependents | Number of dependents |
| Education | Graduate / Not Graduate |
| Self_Employed | Yes/No |
| ApplicantIncome | Applicant's monthly income |
| CoapplicantIncome | Co-applicant income |
| LoanAmount | Loan amount requested |
| Loan_Amount_Term | Loan repayment term |
| Credit_History | Credit status (0 or 1) |
| Property_Area | Urban/Semiurban/Rural |
| Loan_Status | Target variable |

---

## 🧹 Preprocessing Pipeline

Implemented in:

```
src/preprocessing_pipeline_catboost.py
```

### Pipeline steps:

✔ Missing value handling  
✔ Categorical encoding  
✔ Numerical transformation (log, scaling)  
✔ Outlier adjustments  
✔ Train-Test splitting  
✔ Consistent preprocessing for training & prediction  

---

## 🤖 Model Training Pipelines

### **1️⃣ CatBoost Model**
File:
```
src/train_pipeline_catboost.py
```
Produces:
- `model/loan_model_catboost.pkl`
- `logs/training_catboost.log`

---

### **2️⃣ XGBoost Model**
File:
```
src/train_pipeline_XGBoost.py
```
Produces:
- `model/loan_model_XGBoost.pkl`
- `logs/training_XGBoost.log`

---

### **3️⃣ RandomForest Model**
Produces:
- `model/loan_model_randomforest.pkl`
- `logs/training_randomforest.log`

---

## 📈 Model Evaluation

Evaluation metrics logged automatically:

- Accuracy  
- Precision  
- Recall  
- F1 Score  
- AUC Score  
- Confusion Matrix  

Logs found under:

```
logs/
```

---

## 🧪 Prediction Script

File:
```
src/predict.py
```

### Performs:

- Load preprocessing pipeline  
- Read `test.csv`  
- Load trained model  
- Generate predictions  
- Save results into:

```
data/predictions.csv
```

Run with:

```bash
python src/predict.py
```

---

## 🔧 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/Loan-prediction.git
cd Loan-prediction
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate   # Mac/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Running Training Pipelines

### Train CatBoost Model
```bash
python src/train_pipeline_catboost.py
```

### Train XGBoost Model
```bash
python src/train_pipeline_XGBoost.py
```

---

## ▶️ Run Predictions

```bash
python src/predict.py
```

Output saved to:

```
data/predictions.csv
```

---

## 📓 Jupyter Notebook

The notebook includes:

- Exploratory Data Analysis (EDA)  
- Feature visualization  
- Model comparison  
- Insights extraction  

File:

```
notebooks/Loan_Approval_Prediction.ipynb
```

---

## 🚀 Future Enhancements

Planned updates:

- Streamlit Web UI for real-time prediction  
- FastAPI deployment for backend API  
- Docker containerization  
- AWS/GCP cloud orchestration  
- Automated CI/CD pipeline  

---

## 🪪 License

This project is licensed under the **MIT License**.

---

## ⭐ Support

If this project helped you, please ⭐ the repo to support further development!

>>>>>>> 7dff558 (Initial commit: restore project after .git removal)
