import logging
import os
import time
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier

from preprocess import full_preprocess   # NEW


# ----------------------------------------------------------------
# Create logs folder
# ----------------------------------------------------------------
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/training_XGBoost.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("===== Training Started =====")

# ----------------------------------------------------------------
# Load dataset
# ----------------------------------------------------------------
logging.info("Loading dataset...")
df = pd.read_csv("data/Dataset.csv")
logging.info(f"Dataset loaded with shape: {df.shape}")

# ----------------------------------------------------------------
# Encode target
# ----------------------------------------------------------------
logging.info("Encoding target variable (Y/N -> 1/0)...")
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# Drop target + Loan_ID
X = df.drop(["Loan_Status", "Loan_ID"], axis=1)

logging.info(f"Feature matrix shape before split: {X.shape}")

# ----------------------------------------------------------------
# Define pipeline
# ----------------------------------------------------------------
pipeline = Pipeline(steps=[
    ("preprocess", FunctionTransformer(full_preprocess, validate=False)),
    ("oversample", RandomOverSampler(random_state=42)),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ))
])

# ----------------------------------------------------------------
# Train-test split
# ----------------------------------------------------------------
logging.info("Splitting dataset into train/validation...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42
)

logging.info(f"Train shape: {X_train.shape}, Validation shape: {X_val.shape}")

# ----------------------------------------------------------------
# Train model
# ----------------------------------------------------------------
logging.info("Starting model training...")
start = time.time()
pipeline.fit(X_train, y_train)
end = time.time()
logging.info(f"Training time: {end - start:.2f} seconds")

# ----------------------------------------------------------------
# Save model
# ----------------------------------------------------------------
logging.info("Saving trained model...")
pickle.dump(pipeline, open("model/loan_model_XGBoost.pkl", "wb"))
logging.info("Model saved to model/loan_model_XGBoost.pkl")

# ----------------------------------------------------------------
# Evaluate model
# ----------------------------------------------------------------
logging.info("Evaluating model...")

y_pred = pipeline.predict(X_val)
acc = accuracy_score(y_val, y_pred)
logging.info(f"Validation Accuracy: {acc}")

logging.info(f"Model Parameters: {pipeline.named_steps['model'].get_params()}")
logging.info(f"Sample Predictions: {pipeline.predict(X_val.head(5))}")
logging.info(f"Sample Actual: {y_val.head(5).tolist()}")

cm = confusion_matrix(y_val, y_pred)
logging.info(f"Confusion Matrix:\n{cm}")

logging.info("===== Training Finished =====")

print("Model trained successfully → Saved at /model/loan_model_XGBoost.pkl")
