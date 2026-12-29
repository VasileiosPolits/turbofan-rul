"""Train baseline RUL models and log them to MLflow."""
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from turbofan_rul.data import RUL_CAP, SENSOR_COLS, SETTING_COLS, add_rul, load_raw

DATA_DIR = Path("data/raw")
SEED = 42
DROP_COLS: list[str] = [
    "setting_3", "s_1", "s_5", "s_10", "s_16", "s_18", "s_19",
]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_experiment(name, model, X_train, y_train, X_test, y_test) -> float:
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"model": name, "rul_cap": RUL_CAP,
                           "n_features": X_train.shape[1], "seed": SEED})
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        score = rmse(y_test, preds)
        results = pd.DataFrame({"true_rul": y_test, "predicted_rul": preds.round(0)})
        mlflow.log_text(results.to_csv(index=False), "predictions.csv")
        mlflow.log_metric("test_rmse", score)
        print(f"{name}: test RMSE = {score:.2f}")
        return score


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("turbofan-rul-fd001")

    train_df = add_rul(load_raw(DATA_DIR / "train_FD001.txt"))

    test_df = load_raw(DATA_DIR / "test_FD001.txt")
    test_last = (
        test_df.sort_values(["unit", "cycle"])
        .groupby("unit", sort=True)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )
    y_test = pd.read_csv(
        DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None
    ).iloc[:, 0]

    if len(test_last) != len(y_test):
        raise ValueError(
            "Expected one RUL value for each test engine: "
            f"found {len(test_last)} engines and {len(y_test)} RUL values."
        )

    feature_cols = [
        col for col in SETTING_COLS + SENSOR_COLS if col not in DROP_COLS
    ]
    X_train = train_df[feature_cols]
    y_train = train_df["rul"]
    X_test = test_last[feature_cols]

    run_experiment(
        "LinearRegression",
        LinearRegression(),
        X_train,
        y_train,
        X_test,
        y_test,
    )
    run_experiment(
        "RandomForestRegressor",
        RandomForestRegressor(random_state=SEED),
        X_train,
        y_train,
        X_test,
        y_test,
    )

if __name__ == "__main__":
    main()