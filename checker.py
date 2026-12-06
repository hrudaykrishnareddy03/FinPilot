import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

MODEL_PATH = "models/checker.joblib"
DATA_PATH = "data/paysim_sample.csv"
FEATURES = ["log_amount", "is_transfer", "is_cash_out"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Only uses columns that don't leak the label (no balance columns)."""
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amount"].astype(float))
    out["hour"] = (df["step"].astype(int) - 1) % 24 if "step" in df else 0
    t = df["type"].astype(str).str.upper() if "type" in df else pd.Series("", index=df.index)
    out["is_transfer"] = (t == "TRANSFER").astype(int)
    out["is_cash_out"] = (t == "CASH_OUT").astype(int)
    return out


def train():
    df = pd.read_csv(DATA_PATH)
    X, y = build_features(df)[FEATURES], df["isFraud"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    model = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        n_jobs=-1, random_state=42)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    print(f"precision: {precision_score(y_te, pred):.3f}")
    print(f"recall:    {recall_score(y_te, pred):.3f}")
    print(f"F1:        {f1_score(y_te, pred):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_te, proba):.3f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)


def flag_transactions(df: pd.DataFrame, threshold=0.9):
    model = joblib.load(MODEL_PATH)
    feats = build_features(df)[FEATURES]
    scores = model.predict_proba(feats)[:, 1]
    if "type" in df:                                   # PaySim: fraud only happens here
        in_scope = df["type"].astype(str).str.upper().isin(["TRANSFER", "CASH_OUT"])
        scores = np.where(in_scope, scores, 0.0)
    df = df.assign(risk_score=scores)
    return df[df.risk_score > threshold].sort_values("risk_score", ascending=False)

if __name__ == "__main__":
    train()   # run once: python checker.py