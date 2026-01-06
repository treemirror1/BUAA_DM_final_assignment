from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ENCODINGS = ("utf-8", "utf-8-sig", "latin1")


def load_weather(csv_path: Path) -> pd.DataFrame:
    last_error = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(csv_path, encoding=enc)
        except Exception as exc:
            last_error = exc
    raise last_error


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [c for c in df.columns if c != "date"]
    cleaned = df.copy()
    cleaned[numeric_cols] = cleaned[numeric_cols].replace(-9999, np.nan).astype(float)
    cleaned[numeric_cols] = (
        cleaned[numeric_cols]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
    )
    return cleaned


def make_windows(
    features: np.ndarray, target: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    if window <= 0:
        raise ValueError("window must be positive")
    Xs = []
    ys = []
    for i in range(len(features) - window):
        Xs.append(features[i : i + window])
        ys.append(target[i + window])
    return np.asarray(Xs), np.asarray(ys)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Weather OT forecasting with sliding windows."
    )
    parser.add_argument("--csv", default="weather.csv", help="path to csv")
    parser.add_argument("--window", type=int, default=12, help="window size")
    parser.add_argument(
        "--test-ratio", type=float, default=0.2, help="test split ratio"
    )
    parser.add_argument("--max-iter", type=int, default=120, help="boosting rounds")
    parser.add_argument("--max-depth", type=int, default=4, help="tree depth")
    parser.add_argument(
        "--learning-rate", type=float, default=0.08, help="learning rate"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"csv not found: {csv_path}")
        return 1

    df = clean_weather(load_weather(csv_path))
    if "OT" not in df.columns:
        print("OT column not found in data.")
        return 1

    feature_cols = [c for c in df.columns if c not in ("date", "OT")]
    features = df[feature_cols].to_numpy(dtype=float)
    target = df["OT"].to_numpy(dtype=float)

    X, y = make_windows(features, target, args.window)
    X = X.reshape(X.shape[0], -1)

    split_idx = int(len(X) * (1 - args.test_ratio))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = HistGradientBoostingRegressor(
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        random_state=42,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = root_mean_squared_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    print(f"samples: {X.shape[0]}")
    print(f"features per sample: {X.shape[1]}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
