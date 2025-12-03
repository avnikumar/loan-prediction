import logging
import os
import sys
import pickle
import pandas as pd

# Setup
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/prediction.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("===== Prediction Started =====")

MODEL_PATH = "model/loan_model_XGBoost.pkl"
TEST_PATH = "data/test.csv"
OUTPUT_PATH = "data/predictions.csv"

# 1) load model pipeline
try:
    logging.info(f"Loading trained model: {MODEL_PATH}")
    model = pickle.load(open(MODEL_PATH, "rb"))
    logging.info("Model loaded successfully.")
except Exception as e:
    logging.exception("Failed loading model")
    sys.exit(f"Model load failed: {e}")

# 2) load test data
try:
    df_test = pd.read_csv(TEST_PATH)
    logging.info(f"Test dataset loaded: {df_test.shape}")
    logging.info("Test data (head):\n" + df_test.head(10).to_string())
except Exception as e:
    logging.exception("Failed loading test CSV")
    sys.exit(f"Test CSV load failed: {e}")

# 3) Drop columns not required (Loan_ID optional; Loan_Status may be present in your test file)
drop_cols = ["Loan_ID", "Loan_Status"]
for c in drop_cols:
    if c in df_test.columns:
        df_test = df_test.drop(columns=c)
        logging.info(f"Dropped column from input: {c}")

# 4) Basic checks: ensure required raw columns exist (we expect original raw columns)
required_raw = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area"
]
missing = [c for c in required_raw if c not in df_test.columns]
if missing:
    logging.error(f"Missing raw input columns required for preprocessing: {missing}")
    sys.exit(f"Missing columns in test CSV: {missing}")

# 5) Make predictions (pipeline contains preprocess+sampler+model)
try:
    logging.info("Running model.predict() — pipeline includes preprocessing.")
    preds_num = model.predict(df_test)   # df_test is raw; pipeline preprocesses it
    preds_label = ["Y" if int(p) == 1 else "N" for p in preds_num]

    logging.info("Numeric predictions (sample): " + str(preds_num[:10].tolist()))
    logging.info("Label predictions (sample): " + str(preds_label[:10]))
except Exception as e:
    logging.exception("Prediction failed")
    sys.exit(f"Prediction failed: {e}")

# 6) Save results (append to original test file if present; otherwise create new)
try:
    # if original test file had extra columns, we want to return the original rows with predictions
    df_out = pd.read_csv(TEST_PATH)
    df_out["Predicted_Loan_Status"] = preds_label
    df_out.to_csv(OUTPUT_PATH, index=False)
    logging.info(f"Predictions saved to {OUTPUT_PATH}")
except Exception as e:
    logging.exception("Failed saving predictions")
    sys.exit(f"Failed to save predictions: {e}")

logging.info("===== Prediction Finished =====")
print("Prediction finished. Results saved to", OUTPUT_PATH)
