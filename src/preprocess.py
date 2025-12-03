import numpy as np
import pandas as pd

def full_preprocess(df):
    df = df.copy()

    # =====================================
    # 1. Fix Dependents (VERY IMPORTANT)
    # =====================================
    df["Dependents"] = (
        df["Dependents"]
        .astype(str)             # convert everything to string
        .str.strip()             # remove spaces
        .replace({"nan": "0", "": "0", "3+": "3"})  # fix invalid
        .fillna("0")             # fix real NaN
    )

    df["Dependents"] = df["Dependents"].astype(int)   # safe now


    # =====================================
    # 2. Fix missing numeric
    # =====================================
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mean())
    df["Credit_History"] = df["Credit_History"].fillna(1).astype(float)


    # =====================================
    # 3. Fix missing categorical
    # =====================================
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])


    # =====================================
    # 4. Manual encodings (NO OrdinalEncoder)
    # =====================================
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
    df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
    df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})

    df["Property_Area"] = df["Property_Area"].map({
        "Urban": 2,
        "Semiurban": 1,
        "Rural": 0
    })


    # =====================================
    # 5. Log features
    # =====================================
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

    df["ApplicantIncomelog"] = np.log(df["ApplicantIncome"] + 1)
    df["LoanAmountlog"] = np.log(df["LoanAmount"] + 1)
    df["Loan_Amount_Term_log"] = np.log(df["Loan_Amount_Term"] + 1)
    df["Total_Income_log"] = np.log(df["Total_Income"] + 1)


    # =====================================
    # 6. Drop original numeric columns
    # =====================================
    df = df.drop(
        ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
         "Loan_Amount_Term", "Total_Income"],
        axis=1
    )

    return df
