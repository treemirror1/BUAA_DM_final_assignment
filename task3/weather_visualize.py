from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from weather_forecast import clean_weather, load_weather, make_windows


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot OT prediction vs actual.")
    parser.add_argument("--csv", default="weather.csv", help="path to csv")
    parser.add_argument("--window", type=int, default=12, help="window size")
    parser.add_argument(
        "--test-ratio", type=float, default=0.2, help="test split ratio"
    )
    parser.add_argument("--max-iter", type=int, default=60, help="boosting rounds")
    parser.add_argument("--max-depth", type=int, default=4, help="tree depth")
    parser.add_argument(
        "--learning-rate", type=float, default=0.08, help="learning rate"
    )
    parser.add_argument(
        "--plot-len", type=int, default=500, help="number of points to plot"
    )
    parser.add_argument(
        "--output", default="forecast_plot.png", help="output image path"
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

    dates = pd.to_datetime(df["date"], errors="coerce")
    label_dates = dates[args.window :].reset_index(drop=True)

    X, y = make_windows(features, target, args.window)
    X = X.reshape(X.shape[0], -1)

    split_idx = int(len(X) * (1 - args.test_ratio))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    date_test = label_dates.iloc[split_idx:]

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

    if args.plot_len <= 0:
        print("plot_len must be positive")
        return 1

    plot_len = min(args.plot_len, len(y_test))
    if plot_len == 0:
        print("no test samples to plot")
        return 1

    y_plot = y_test[-plot_len:]
    pred_plot = pred[-plot_len:]
    date_plot = date_test.iloc[-plot_len:]

    plt.figure(figsize=(12, 4))
    plt.plot(date_plot, y_plot, label="Actual OT", linewidth=1.2)
    plt.plot(date_plot, pred_plot, label="Predicted OT", linewidth=1.2)
    plt.title("OT Prediction vs Actual (Test Set)")
    plt.xlabel("Time")
    plt.ylabel("OT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"saved plot to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
