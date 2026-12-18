import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from mapie.regression import SplitConformalRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model_bundle.joblib"

PARAMETERS = {
    "learning_rate": 0.11861663446573512,
    "max_depth": 10,
    "n_estimators": 233,
    "subsample": 0.7993292420985183,
    "colsample_bytree": 0.7468055921327309,
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
}


def load_and_prepare_data():
    train = pd.read_csv(
        PROJECT_DIR / "train.csv",
        nrows=500_000,
        parse_dates=["date"],
    )
    items = pd.read_csv(PROJECT_DIR / "items.csv")

    perishable_ids = items.loc[items["perishable"] == 1, "item_nbr"]
    df = train.loc[train["item_nbr"].isin(perishable_ids)].copy()
    df["unit_sales"] = df["unit_sales"].clip(lower=0)
    df = df.sort_values(["date", "store_nbr", "item_nbr"]).copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    grouped_sales = df.groupby(["store_nbr", "item_nbr"])["unit_sales"]
    df["lag_1"] = grouped_sales.shift(1)
    df["lag_7"] = grouped_sales.shift(7)
    df["lag_14"] = grouped_sales.shift(14)
    df["rolling_7"] = grouped_sales.transform(
        lambda series: series.shift(1).rolling(7, min_periods=1).mean()
    )
    df["rolling_14"] = grouped_sales.transform(
        lambda series: series.shift(1).rolling(14, min_periods=1).mean()
    )
    lag_columns = ["lag_1", "lag_7", "lag_14", "rolling_7", "rolling_14"]
    df[lag_columns] = df[lag_columns].fillna(0)

    df.drop(columns=["date", "id"], errors="ignore", inplace=True)
    X = df.drop(columns=["unit_sales"])
    y = df["unit_sales"]
    y_log = np.log1p(y)
    return X, y, y_log


def main():
    X, y, y_log = load_and_prepare_data()
    (
        X_train,
        X_temp,
        y_train,
        y_temp,
        y_log_train,
        y_log_temp,
    ) = train_test_split(X, y, y_log, test_size=0.2, shuffle=False)

    model = lgb.LGBMRegressor(**PARAMETERS)
    model.fit(X_train, y_log_train)

    X_calib, X_eval, y_calib, y_eval, y_log_calib, y_log_eval = (
        train_test_split(
            X_temp,
            y_temp,
            y_log_temp,
            test_size=0.5,
            shuffle=False,
        )
    )

    mapie = SplitConformalRegressor(
        estimator=model,
        confidence_level=0.92,
        prefit=True,
    )
    mapie.conformalize(X_calib, y_log_calib)

    y_pred_log, interval_log = mapie.predict_interval(X_eval)
    y_pred = np.maximum(np.expm1(np.asarray(y_pred_log).reshape(-1)), 0)
    lower_bound = np.maximum(
        np.expm1(np.asarray(interval_log[:, 0, 0]).reshape(-1)),
        0,
    )
    upper_bound = np.maximum(
        np.expm1(np.asarray(interval_log[:, 1, 0]).reshape(-1)),
        0,
    )
    y_eval_arr = y_eval.values

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_eval_arr, y_pred))),
        "mae": float(mean_absolute_error(y_eval_arr, y_pred)),
        "coverage": float(
            np.mean(
                (y_eval_arr >= lower_bound) & (y_eval_arr <= upper_bound)
            )
        ),
        "average_interval_width": float(
            np.mean(upper_bound - lower_bound)
        ),
    }

    bundle = {
        "model": model,
        "mapie": mapie,
        "feature_columns": list(X.columns),
        "parameters": PARAMETERS,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)

    print(json.dumps(metrics, indent=2))
    print(f"Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
