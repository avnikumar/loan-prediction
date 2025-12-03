import logging
import os
import time
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, confusion_matrix

from preprocess import preprocess_missing_values, add_log_features
from catboost import CatBoostClassifier


# ------------------------------
# Logging Setup
# ------------------------------

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/training_catboost.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("===== CatBoost Training Started =====")


# ------------------------------
# 1. Load dataset
# ------------------------------

logging.info("Loading dataset...")
df = pd.read_csv("data/Dataset.csv")
logging.info(f"Dataset loaded with shape: {df.shape}")


# ------------------------------
# 2. Preprocessing
# ------------------------------

logging.info("Applying missing value preprocessing...")
df = preprocess_missing_values(df)

logging.info("Applying log feature transformations...")
df = add_log_features(df)


# ------------------------------
# 3. Target & Features
# ------------------------------

logging.info("Encoding target variable (Y/N -> 1/0)...")
y = df["Loan_Status"].map({"Y": 1, "N": 0})
logging.info(f"Original class distribution: {y.value_counts().to_dict()}")

X = df.drop("Loan_Status", axis=1)
X = X.drop("Loan_ID", axis=1)

logging.info(f"Final feature matrix shape: {X.shape}")


# ------------------------------
# 4. CatBoost categorical feature indexes
# ------------------------------

categorical_cols = [
    "Gender", "Married", "Dependents",
    "Education", "Self_Employed", "Property_Area"
]

cat_feature_indices = [X.columns.get_loc(col) for col in categorical_cols]
logging.info(f"Categorical feature indices: {cat_feature_indices}")


# ------------------------------
# 5. CatBoost Pipeline
# ------------------------------

pipeline = Pipeline(steps=[
    ("oversample", RandomOverSampler(random_state=42)),

    ("model", CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=42,
        verbose=False
    ))
])


# ------------------------------
# 6. Train-test split
# ------------------------------

logging.info("Splitting dataset (75% train / 25% validation)...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42
)

logging.info(f"Train shape: {X_train.shape}, Validation shape: {X_val.shape}")


# ------------------------------
# 7. Training CatBoost
# ------------------------------

logging.info("Starting CatBoost training...")
start = time.time()

pipeline.fit(
    X_train,
    y_train,
    model__cat_features=cat_feature_indices
)

end = time.time()
logging.info(f"Training time: {end - start:.2f} seconds")
logging.info("Training completed successfully.")


# ------------------------------
# 8. Save model
# ------------------------------

logging.info("Saving model...")
pickle.dump(pipeline, open("model/loan_model_catboost.pkl", "wb"))
logging.info("Model saved to model/loan_model_catboost.pkl")
print("Model trained successfully → Saved at /model/loan_model_catboost.pkl")


# ------------------------------
# 9. Evaluation
# ------------------------------

logging.info("Evaluating CatBoost model...")
y_pred = pipeline.predict(X_val)
acc = accuracy_score(y_val, y_pred)

logging.info(f"Validation Accuracy: {acc}")
print("Validation Accuracy:", acc)


# ------------------------------
# 10. Additional logs
# ------------------------------

# Model Parameters
logging.info(f"Model Parameters: {pipeline.named_steps['model'].get_params()}")

# Sample Predictions
sample_pred = pipeline.predict(X_val.head(5))
logging.info(f"Sample Predictions: {sample_pred}")
logging.info(f"Sample Actual: {y_val.head(5).tolist()}")

# Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
logging.info(f"Confusion Matrix:\n{cm}")


# ------------------------------
# Finish
# ------------------------------

logging.info("===== CatBoost Training Finished =====")
