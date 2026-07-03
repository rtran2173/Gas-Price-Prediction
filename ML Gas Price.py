"""
Gas Price Prediction Model
===========================
A model for predicting gas prices using historical data.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    """
    Expects a CSV with at least:
        date, gas_price
    Using data from https://fred.stlouisfed.org/series/GASREGW
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Calendar features
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Lag features (previous prices are strong predictors)
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f"lag_{lag}"] = df["gas_price"].shift(lag)

    # Rolling stats
    df["rolling_mean_7"] = df["gas_price"].shift(1).rolling(7).mean()
    df["rolling_std_7"] = df["gas_price"].shift(1).rolling(7).std()
    df["rolling_mean_30"] = df["gas_price"].shift(1).rolling(30).mean()

    # Drop rows with NaNs created by lagging/rolling
    df = df.dropna().reset_index(drop=True)
    return df


# ---------------------------------------------------------
# 3. Train / evaluate
# ---------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in ["date", "gas_price"]]
    X = df[feature_cols]
    y = df["gas_price"]

    # Time-respecting split: no shuffling for time series
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=8, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        # Naive baseline: predict "tomorrow = today" (lag_1)
        baseline_preds = X_test["lag_1"]
        baseline_mae = mean_absolute_error(y_test, baseline_preds)

        results[name] = {
            "model": model,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "baseline_MAE": baseline_mae,
        }

        print(f"\n--- {name} ---")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")
        print(f"(naive baseline MAE: {baseline_mae:.4f} -- beat this to be useful)")

    return results, X_test, y_test


# ---------------------------------------------------------
# 4. Predict next value
# ---------------------------------------------------------
def predict_next(model, df: pd.DataFrame, feature_cols: list):
    """Predict the next gas price using the most recent row's features."""
    latest = df[feature_cols].iloc[[-1]]
    return model.predict(latest)[0]


if __name__ == "__main__":
    # 1. Point this at your actual data file
    raw_df = load_data("gas_prices.csv")

    # 2. Build features
    feat_df = engineer_features(raw_df)

    # 3. Train + evaluate
    results, X_test, y_test = train_and_evaluate(feat_df)

    # 4. Use the best model to predict the next price
    best_model = results["RandomForest"]["model"]
    feature_cols = [c for c in feat_df.columns if c not in ["date", "gas_price"]]
    next_price = predict_next(best_model, feat_df, feature_cols)
    print(f"\nPredicted next gas price: ${next_price:.2f}")