#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"


def load_xy(path):
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


def split_data(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def fit_model(X_train, y_train, seed=42):
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    return pipe.fit(X_train, y_train)


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    return {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, y_score)),
    }


def write_metrics(out_dir, metrics):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path


def save_pipeline(out_dir, model):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pipeline.joblib"
    joblib.dump(model, path)
    return path


def parse_args():
    p = argparse.ArgumentParser(description="Train a logistic regression fraud detector")
    p.add_argument("--data", default="creditcard.csv")
    p.add_argument("--output", default="results")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    X, y = load_xy(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y, args.test_size, args.seed)
    model = fit_model(X_train, y_train, args.seed)
    out = Path(args.output)
    save_pipeline(out, model)
    metrics = evaluate(model, X_test, y_test)
    write_metrics(out, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
