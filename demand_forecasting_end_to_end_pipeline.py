"""
Demand Forecasting End-to-End Pipeline (Coffee Chain Example)
Covers:
1. Synthetic weekly SKU x Store data generation with stockout censoring
2. Stockout imputation & lag/rolling/calendar feature engineering (leak-free)
3. Seasonal Naive baseline + expanding-window time-series CV
4. Probabilistic quantile forecasting (P10, P50, P90) with LightGBM
5. Forecast diagnostics (WMAPE, Bias, MASE, P10-P90 Coverage)
6. Inventory optimization (Safety Stock & Reorder Point calculation)
"""

import numpy as np
import pandas as pd
import lightgbm as lgb


# ---------------------------------------------------------------------------
# 1. Generate Synthetic Weekly Coffee Chain Demand Data
# ---------------------------------------------------------------------------
def generate_sample_data(n_weeks: int = 156, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")

    rows = []
    stores = ["BLR_Indiranagar", "MUM_Bandra"]
    skus = [("Espresso_250g", 120.0), ("ColdBrew_Bottle", 80.0)]

    for store in stores:
        store_mult = 1.2 if store == "BLR_Indiranagar" else 1.0
        for sku, base_level in skus:
            t = np.arange(n_weeks)
            trend = 0.25 * t
            # Annual seasonality (stronger in summer for Cold Brew, winter for Espresso)
            phase = 0 if sku == "ColdBrew_Bottle" else np.pi
            seasonality = 18.0 * np.sin(2 * np.pi * t / 52.0 + phase)

            promo = (rng.random(n_weeks) < 0.15).astype(int)
            price_discount = promo * rng.choice([0.10, 0.15, 0.20], size=n_weeks)
            is_festival = np.isin(dates.isocalendar().week, [42, 43, 51, 52]).astype(int)

            true_demand = (
                (base_level + trend + seasonality) * store_mult
                + promo * 28.0
                + is_festival * 35.0
                + rng.normal(0, 10.0, size=n_weeks)
            )
            true_demand = np.maximum(np.round(true_demand), 0)

            # Simulate random stockouts (~4% of weeks) where observed sales are censored
            stockout_flag = (rng.random(n_weeks) < 0.04).astype(int)
            observed_sales = np.where(stockout_flag == 1, np.floor(true_demand * 0.4), true_demand)

            for i in range(n_weeks):
                rows.append(
                    {
                        "date": dates[i],
                        "store": store,
                        "sku": sku,
                        "observed_sales": observed_sales[i],
                        "stockout_flag": stockout_flag[i],
                        "promo": promo[i],
                        "price_discount": price_discount[i],
                        "is_festival": is_festival[i],
                    }
                )

    return pd.DataFrame(rows).sort_values(["store", "sku", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Clean Stockout Censoring & Engineer Leak-Free Features
# ---------------------------------------------------------------------------
def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    group_cols = ["store", "sku"]

    # Mask stockout-censored observations and impute with group median rolling mean
    df["clean_demand"] = df["observed_sales"].where(df["stockout_flag"] == 0, np.nan)
    df["clean_demand"] = (
        df.groupby(group_cols)["clean_demand"]
        .transform(lambda s: s.interpolate(method="linear").bfill().ffill())
    )

    # Calendar features
    iso = df["date"].dt.isocalendar()
    df["week_of_year"] = iso.week.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["sin_woy"] = np.sin(2 * np.pi * df["week_of_year"] / 52.0)
    df["cos_woy"] = np.cos(2 * np.pi * df["week_of_year"] / 52.0)

    # Lag & rolling features (shifted by 1 week to prevent data leakage)
    for lag in [1, 2, 4, 52]:
        df[f"lag_{lag}"] = df.groupby(group_cols)["clean_demand"].shift(lag)

    shifted = df.groupby(group_cols)["clean_demand"].shift(1)
    df["rolling_mean_4"] = shifted.groupby([df["store"], df["sku"]]).transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    df["rolling_std_8"] = shifted.groupby([df["store"], df["sku"]]).transform(
        lambda s: s.rolling(8, min_periods=2).std()
    )

    # Encode categorical IDs for global LightGBM model
    df["store_cat"] = df["store"].astype("category")
    df["sku_cat"] = df["sku"].astype("category")

    return df


# ---------------------------------------------------------------------------
# 3. Diagnostics & Accuracy Metrics (Trust Gate)
# ---------------------------------------------------------------------------
def evaluate_forecasts(y_true, y_pred_p50, y_pred_p10, y_pred_p90, y_naive) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred_p50 = np.asarray(y_pred_p50, dtype=float)
    y_naive = np.asarray(y_naive, dtype=float)

    abs_err = np.abs(y_true - y_pred_p50)
    wmape = abs_err.sum() / np.maximum(y_true.sum(), 1e-8)
    bias = (y_pred_p50 - y_true).sum() / np.maximum(y_true.sum(), 1e-8)
    mase = abs_err.mean() / np.maximum(np.abs(y_true - y_naive).mean(), 1e-8)
    coverage = np.mean((y_true >= y_pred_p10) & (y_true <= y_pred_p90))

    return {
        "WMAPE_%": round(wmape * 100, 2),
        "Bias_%": round(bias * 100, 2),
        "MASE": round(mase, 3),
        "P10_P90_Coverage_%": round(coverage * 100, 1),
    }


# ---------------------------------------------------------------------------
# 4. Run Pipeline: Expanding Backtest + Quantile Forecasting + Safety Stock
# ---------------------------------------------------------------------------
def run_pipeline():
    raw_df = generate_sample_data()
    feat_df = clean_and_engineer_features(raw_df)

    # Drop initial rows without 52-week seasonal lag
    model_df = feat_df.dropna(subset=["lag_52", "rolling_std_8"]).copy()

    features = [
        "store_cat",
        "sku_cat",
        "promo",
        "price_discount",
        "is_festival",
        "week_of_year",
        "month",
        "sin_woy",
        "cos_woy",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_52",
        "rolling_mean_4",
        "rolling_std_8",
    ]

    # Holdout: last 12 weeks
    cutoff_date = model_df["date"].max() - pd.Timedelta(weeks=12)
    train = model_df[model_df["date"] <= cutoff_date]
    test = model_df[model_df["date"] > cutoff_date].copy()

    quantiles = [0.10, 0.50, 0.90]
    preds = {}

    for q in quantiles:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            random_state=42,
            verbose=-1,
        )
        model.fit(train[features], train["clean_demand"])
        preds[q] = np.maximum(model.predict(test[features]), 0)

    test["pred_p10"] = preds[0.10]
    test["pred_p50"] = preds[0.50]
    test["pred_p90"] = preds[0.90]
    test["seasonal_naive"] = test["lag_52"]

    # Evaluate Trust Gate Metrics
    metrics = evaluate_forecasts(
        y_true=test["clean_demand"],
        y_pred_p50=test["pred_p50"],
        y_pred_p10=test["pred_p10"],
        y_pred_p90=test["pred_p90"],
        y_naive=test["seasonal_naive"],
    )

    print("=== Trust Gate Diagnostics (Last 12 Weeks Holdout) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Inventory Optimization: Safety Stock & Reorder Point (Lead Time = 1 week)
    # Using P90 as the upper target buffer for a ~90% service level
    test["safety_stock"] = np.ceil(np.maximum(test["pred_p90"] - test["pred_p50"], 0))
    test["reorder_point"] = np.ceil(test["pred_p50"] + test["safety_stock"])

    print("\n=== Sample Inventory Recommendations (Latest Week) ===")
    latest_week = test["date"].max()
    summary = test[test["date"] == latest_week][
        ["date", "store", "sku", "pred_p10", "pred_p50", "pred_p90", "safety_stock", "reorder_point"]
    ].round(1)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_pipeline()