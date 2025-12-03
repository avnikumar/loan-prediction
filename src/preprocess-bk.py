import numpy as np
import pandas as pd

def preprocess_missing_values(df):
    df = df.copy()

    # 1. Fill numerical null
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mean())
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mean())

    # 2. Fill categorical null
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
    df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
    df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
    df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

    # 3. Convert '3+' → '4' (IMPORTANT: From my notebook)
    #df["Dependents"] = df["Dependents"].replace("3+", "4")
    df["Dependents"] = df["Dependents"].replace({"3+": "4", "3": "4"})


    return df

def add_log_features(df):
    df = df.copy()

    # 1. Create Total_Income
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

    # 2. Log transformations
    # Reduces effect of outliers
    # Makes patterns clearer
    # Improves regression performance
    # Helps algorithms that assume normal-like data
    # np.log() compresses large values more than small ones
    # +1 avoids log(0)
    df["ApplicantIncomelog"]      = np.log(df["ApplicantIncome"] + 1)
    df["LoanAmountlog"]           = np.log(df["LoanAmount"] + 1)
    df["Loan_Amount_Term_log"]    = np.log(df["Loan_Amount_Term"] + 1)
    df["Total_Income_log"]        = np.log(df["Total_Income"] + 1)

    # 3. Drop original columns (in correct order)
    cols_to_drop = [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Total_Income"
    ]
    df = df.drop(columns=cols_to_drop)

    return df
