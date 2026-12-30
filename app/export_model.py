"""Train the selected Logistic Regression model (same steps as the notebook)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "6.BNPL_dataset.csv"

NUMERIC = ["Age", "Income_USD", "Credit_Score", "Total_BNPL_Active_Loans",
           "Total_BNPL_Debt_USD", "Average_Transaction_Value_USD"]
CATEGORICAL = ["Employment_Status", "Late_Payment_History",
               "Shopping_Category_Most_Frequent"]


def add_ratios(x):
    """Add Debt_Per_Loan and Debt_to_Income_Ratio after imputation."""
    x = np.asarray(x, dtype=float)
    income, loans, debt = x[:, 1], x[:, 3], x[:, 4]
    per_loan = np.divide(debt, loans, out=np.zeros_like(debt), where=loans != 0)
    to_income = np.divide(debt, income, out=np.zeros_like(debt), where=income != 0)
    return np.column_stack([x, per_loan, to_income])


def load_data():
    df = pd.read_csv(DATA).drop_duplicates().copy()

    for col in CATEGORICAL:
        df[col] = df[col].str.strip().str.lower().replace({
            "free-lancer": "freelancer", "un-employed": "unemployed",
            "y": "yes", "n": "no", "electronic": "electronics",
            "home furniture": "home/furniture",
            "groceries essentials": "groceries/essentials",
        }).astype(object)
        df[col] = df[col].where(df[col].notna(), np.nan)

    df.loc[~df["Age"].between(18, 80), "Age"] = np.nan
    df.loc[df["Income_USD"] <= 0, "Income_USD"] = np.nan
    df.loc[~df["Credit_Score"].between(300, 850), "Credit_Score"] = np.nan
    loans = "Total_BNPL_Active_Loans"
    df.loc[(df[loans] < 0) | (df[loans] > 10), loans] = np.nan
    df.loc[df["Total_BNPL_Debt_USD"] < 0, "Total_BNPL_Debt_USD"] = np.nan
    return df


def train():
    df = load_data()
    X, y = df[NUMERIC + CATEGORICAL], df["Default_Risk"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("ratios", FunctionTransformer(add_ratios)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    model = Pipeline([
        ("prep", ColumnTransformer([("num", numeric, NUMERIC),
                                    ("cat", categorical, CATEGORICAL)])),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=42)),
    ])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    scores = {
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "high_recall": recall_score(y_test, pred, labels=["High"], average="macro"),
    }
    return model, scores


if __name__ == "__main__":
    model, scores = train()
    load_data().to_csv(ROOT / "data" / "processed" / "bnpl_clean.csv", index=False)
    joblib.dump(model, ROOT / "app" / "model.joblib")
    print(scores)
