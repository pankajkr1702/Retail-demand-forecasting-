"""
Store-Item Sales Forecasting — Model Pipeline
================================================
5 years training data (2013-2017), predict Jan-Mar 2018
500 store-item combinations, 10 stores × 50 items
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


# ── Feature Engineering ───────────────────────────────────────────────────────

def make_features(df):
    df = df.copy()
    df["date"]  = pd.to_datetime(df["date"])
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    # Calendar features
    df["year"]         = df["date"].dt.year
    df["month"]        = df["date"].dt.month
    df["day"]          = df["date"].dt.day
    df["day_of_week"]  = df["date"].dt.dayofweek
    df["day_of_year"]  = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"]      = df["date"].dt.quarter
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"]   = df["date"].dt.is_month_end.astype(int)

    # Cyclical encoding — avoids discontinuity at month/week boundaries
    df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"]    = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["doy_sin"]    = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["doy_cos"]    = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Trend feature (days since first date)
    origin = pd.Timestamp("2013-01-01")
    df["days_since_start"] = (df["date"] - origin).dt.days

    if "sales" in df.columns:
        grp = df.groupby(["store", "item"])["sales"]

        # Lag features (use recent history)
        for lag in [7, 14, 21, 28, 91, 182, 365]:
            df[f"lag_{lag}"] = grp.shift(lag)

        # Rolling statistics (shifted by 1 to avoid leakage)
        for window in [7, 14, 30, 60, 90]:
            rolled = grp.shift(1).groupby([df["store"], df["item"]]) \
                        .transform(lambda x: x.rolling(window, min_periods=1).mean())
            df[f"roll_mean_{window}"] = rolled

        for window in [7, 14, 30]:
            rolled_std = grp.shift(1).groupby([df["store"], df["item"]]) \
                            .transform(lambda x: x.rolling(window, min_periods=1).std())
            df[f"roll_std_{window}"] = rolled_std

        # Expanding mean (overall average for this store-item)
        df["expanding_mean"] = grp.shift(1).groupby([df["store"], df["item"]]) \
                                   .transform(lambda x: x.expanding().mean())

        # Same week last year
        df["lag_364"] = grp.shift(364)
        df["lag_365"] = grp.shift(365)

        # Store and item mean sales (global)
        store_mean = df.groupby("store")["sales"].transform("mean")
        item_mean  = df.groupby("item")["sales"].transform("mean")
        df["store_mean_sales"] = store_mean
        df["item_mean_sales"]  = item_mean

    return df


FEATURE_COLS = [
    "store", "item",
    "year", "month", "day", "day_of_week", "day_of_year",
    "week_of_year", "quarter", "is_weekend", "is_month_start", "is_month_end",
    "days_since_start",
    "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "lag_7", "lag_14", "lag_21", "lag_28", "lag_91", "lag_182", "lag_365",
    "lag_364",
    "roll_mean_7", "roll_mean_14", "roll_mean_30", "roll_mean_60", "roll_mean_90",
    "roll_std_7", "roll_std_14", "roll_std_30",
    "expanding_mean",
    "store_mean_sales", "item_mean_sales",
]


# ── Model Training ────────────────────────────────────────────────────────────

def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error — competition metric."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(np.where(denom == 0, 0, np.abs(y_true - y_pred) / denom)) * 100


def train_and_evaluate(train_df, val_months=3):
    """
    Train models. Validation = last val_months of training data.
    Returns dict of {model_name: {model, metrics, val_preds, val_df}}
    """
    df = make_features(train_df)
    df = df.dropna(subset=["lag_365"])   # need at least 1 year of history

    cutoff = df["date"].max() - pd.DateOffset(months=val_months)
    train  = df[df["date"] <= cutoff]
    val    = df[df["date"] >  cutoff]

    avail_cols = [c for c in FEATURE_COLS if c in df.columns]
    X_tr, y_tr = train[avail_cols], train["sales"]
    X_val, y_val = val[avail_cols],   val["sales"]

    model_configs = {
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=63,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1
        ) if HAS_LGB else None,
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            random_state=42
        ),
    }

    results = {}
    for name, model in model_configs.items():
        if model is None:
            continue
        model.fit(X_tr, y_tr)
        preds = np.clip(model.predict(X_val), 0, None)
        results[name] = {
            "model": model,
            "avail_cols": avail_cols,
            "MAE":   round(mean_absolute_error(y_val, preds), 3),
            "RMSE":  round(np.sqrt(mean_squared_error(y_val, preds)), 3),
            "SMAPE": round(smape(y_val, preds), 3),
            "val_df": val[["date","store","item","sales"]].copy(),
            "val_preds": preds,
        }

    return results, val


def generate_predictions(best_model, avail_cols, train_df, test_df):
    """Generate predictions for the test set using the best trained model."""
    # Concatenate train + test (test has no sales → fill 0 temporarily)
    test_tmp = test_df.copy()
    test_tmp["sales"] = 0
    combined = pd.concat([train_df, test_tmp[["date","store","item","sales"]]], ignore_index=True)
    combined = make_features(combined)

    test_feat = combined[combined["date"] >= pd.Timestamp("2018-01-01")]
    avail = [c for c in avail_cols if c in test_feat.columns]
    preds = np.clip(best_model.predict(test_feat[avail]), 0, None)
    test_feat = test_feat.copy()
    test_feat["predicted_sales"] = np.round(preds).astype(int)
    return test_feat[["date","store","item","predicted_sales"]]
