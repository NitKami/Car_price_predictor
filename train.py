"""Train and evaluate the car price model, then save the best one to model.pkl.

    python train.py

Prints a comparison of models on the same held-out test set and writes
reports/metrics.json and reports/actual_vs_predicted.png.
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC, ORDINAL, OWNER_ORDER, load_data

SEED = 42
REPORTS = Path("reports")


def make_preprocessor(scale: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        # brands seen fewer than 10 times are grouped as "infrequent", so a rare brand can't break the model
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False), CATEGORICAL),
        ("own", OrdinalEncoder(categories=[OWNER_ORDER]), ORDINAL),
    ])


def log_target(model) -> TransformedTargetRegressor:
    # train on log(price): errors become relative, and exp() can never return a negative price
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def candidates() -> dict:
    return {
        "Median baseline": DummyRegressor(strategy="median"),
        "Linear regression (raw price)": Pipeline([("prep", make_preprocessor(True)), ("model", LinearRegression())]),
        "Ridge (log price)": log_target(Pipeline([("prep", make_preprocessor(True)), ("model", Ridge(alpha=1.0))])),
        "Random forest (log price)": log_target(Pipeline([
            ("prep", make_preprocessor(False)),
            ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
        ])),
        "Gradient boosting (log price)": log_target(Pipeline([
            ("prep", make_preprocessor(False)),
            ("model", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=SEED)),
        ])),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "r2": round(r2_score(y_true, y_pred), 3),
        "rmse": round(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": round(mean_absolute_error(y_true, y_pred)),
        "mape_pct": round(100 * mean_absolute_percentage_error(y_true, y_pred), 1),
        "negative_predictions": int((y_pred < 0).sum()),
    }


def main() -> None:
    df = load_data("Cardetails.csv")
    X, y = df[NUMERIC + CATEGORICAL + ORDINAL], df["selling_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"{len(df)} cars after cleaning | train {len(X_train)} | test {len(X_test)}\n")

    results, fitted = {}, {}
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, model in candidates().items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        model.fit(X_train, y_train)
        metrics = evaluate(y_test, model.predict(X_test))
        metrics["cv_r2_mean"] = round(cv_r2.mean(), 3)
        metrics["cv_r2_std"] = round(cv_r2.std(), 3)
        results[name], fitted[name] = metrics, model
        print(f"{name:32s} test R2 {metrics['r2']:.3f} | CV R2 {metrics['cv_r2_mean']:.3f} ± {metrics['cv_r2_std']:.3f} | "
              f"MAE {metrics['mae']:>9,} | MAPE {metrics['mape_pct']:5.1f}% | negatives {metrics['negative_predictions']}")

    # pick the best model on cross-validation (training data only), not on the test set
    best_name = max((n for n in results if "baseline" not in n), key=lambda n: results[n]["cv_r2_mean"])
    best = fitted[best_name]
    print(f"\nBest by CV R2: {best_name}")

    REPORTS.mkdir(exist_ok=True)
    json.dump({"rows": len(df), "test_rows": len(X_test), "best_model": best_name, "models": results},
              open(REPORTS / "metrics.json", "w"), indent=2)

    pred = best.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test / 1e5, pred / 1e5, s=8, alpha=0.4)
    lim = [0, max(y_test.max(), pred.max()) / 1e5]
    ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
    ax.set(xscale="log", yscale="log", xlabel="Actual price (₹ lakh)", ylabel="Predicted price (₹ lakh)",
           title=f"{best_name}: test set (R² {results[best_name]['r2']})")
    ax.legend()
    fig.savefig(REPORTS / "actual_vs_predicted.png", dpi=120, bbox_inches="tight")

    joblib.dump(best, "model.pkl")
    print("saved model.pkl, reports/metrics.json, reports/actual_vs_predicted.png")


if __name__ == "__main__":
    main()
