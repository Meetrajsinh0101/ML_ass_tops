"""College-fest attendance pipeline: load_data -> preprocess -> train -> evaluate -> save_model.

No scikit-learn: the model is a hand-built single-feature threshold classifier.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "fest_registrations.csv"
MODEL_PATH = HERE / "fest_model.json"
FEATURES = ["reg_days_before", "hostel_distance_km"]
TARGET = "attended"
N_TRAIN = 210


class ThresholdModel:
    """Learns one cut-off on one column: predict 1 when x >= t (or when x < t)."""

    def __init__(self, n_thresholds=100):
        self.n_thresholds = n_thresholds
        self.threshold_ = None
        self.direction_ = None
        self.train_accuracy_ = None

    def _rule(self, x, threshold, direction):
        return x >= threshold if direction == ">=" else x < threshold

    def fit(self, X, y):
        x = np.asarray(X, dtype=float).ravel()
        y = np.asarray(y).ravel()
        best_acc = -1.0
        for direction in (">=", "<"):
            for t in np.linspace(x.min(), x.max(), self.n_thresholds):
                acc = np.mean(self._rule(x, t, direction).astype(int) == y)
                if acc > best_acc:
                    best_acc, self.threshold_, self.direction_ = acc, float(t), direction
        self.train_accuracy_ = float(best_acc)
        return self

    def predict(self, X):
        if self.threshold_ is None:
            raise RuntimeError("Call fit() before predict().")
        x = np.asarray(X, dtype=float).ravel()
        return self._rule(x, self.threshold_, self.direction_).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))

    def describe(self):
        return f"predict attended = 1 when x {self.direction_} {self.threshold_:.3f}"

    def to_dict(self):
        return {"threshold": self.threshold_, "direction": self.direction_}

    @classmethod
    def from_dict(cls, d):
        model = cls()
        model.threshold_, model.direction_ = d["threshold"], d["direction"]
        return model


def load_data(path=DATA_PATH):
    """Read the registrations CSV."""
    return pd.read_csv(path)


def preprocess(df):
    """Drop incomplete rows, fix types and split first 210 rows (train) / rest (test)."""
    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    return X.iloc[:N_TRAIN], y.iloc[:N_TRAIN], X.iloc[N_TRAIN:], y.iloc[N_TRAIN:]


def train(X_train, y_train):
    """Fit one ThresholdModel per column; the best one is chosen on TRAIN accuracy."""
    models = {col: ThresholdModel().fit(X_train[col], y_train) for col in X_train.columns}
    best_feature = max(models, key=lambda c: models[c].train_accuracy_)
    return models, best_feature


def evaluate(models, X, y):
    """Accuracy of every column's model on the given rows."""
    return {col: m.score(X[col], y) for col, m in models.items()}


def save_model(model, feature, metrics, path=MODEL_PATH):
    """Save the best model as JSON."""
    payload = {
        "feature": feature,
        "threshold": model.threshold_,
        "direction": model.direction_,
        "rule": f"predict attended = 1 when {feature} {model.direction_} {model.threshold_:.3f}",
        "metrics": metrics,
    }
    Path(path).write_text(json.dumps(payload, indent=2))
    return path


def main():
    df = load_data()
    X_train, y_train, X_test, y_test = preprocess(df)
    models, best = train(X_train, y_train)
    train_acc = evaluate(models, X_train, y_train)
    test_acc = evaluate(models, X_test, y_test)
    for col in FEATURES:
        print(f"{col:20s} {models[col].describe():45s} train={train_acc[col]:.3f}  test={test_acc[col]:.3f}")
    print("Best model (chosen on train accuracy):", best)
    save_model(models[best], best, {"train_accuracy": train_acc[best], "test_accuracy": test_acc[best]})
    print("Saved", MODEL_PATH.name)


if __name__ == "__main__":
    main()
