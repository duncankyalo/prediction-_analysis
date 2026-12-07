import time
from pathlib import Path
import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import mean_absolute_error

from apps.analytics.cleaning import clean_weather_dataframe
from apps.analytics.features import build_residual_features
from apps.ingestion.client import OpenMeteoService

ARTIFACTS_DIR = Path("ml_artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

TRAINING_CITIES = [
    ("Nairobi", -1.2921, 36.8219),
    ("Mombasa", -4.0435, 39.6682),
    ("Eldoret", 0.5143, 35.2698),
    ("Cairo", 30.0444, 31.2357),
    ("London", 51.5074, -0.1278),
    ("Tokyo", 35.6762, 139.6503),
]


def _fetch_in_chunks(fetch_fn, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    start_dt = pd.Timestamp(start_date)
    end_dt = pd.Timestamp(end_date)
    chunks = []
    cur = start_dt

    while cur <= end_dt:
        chunk_end = min(end_dt, cur + pd.DateOffset(months=6) - pd.Timedelta(days=1))
        s_str, e_str = cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")

        for attempt in range(4):
            try:
                chunks.append(fetch_fn(lat, lon, s_str, e_str))
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"    Retry {attempt + 1}/3 ({s_str}..{e_str}): {exc}")
                time.sleep(2 * (attempt + 1))

        time.sleep(0.3)  # Polite pause between chunks
        cur = chunk_end + pd.Timedelta(days=1)

    return pd.concat(chunks, ignore_index=True)


def build_global_dataset(start_date: str = "2025-01-01", end_date: str = "2026-11-30") -> pd.DataFrame:
    om = OpenMeteoService()
    frames = []

    for name, lat, lon in TRAINING_CITIES:
        print(f"Fetching Historical Forecast + ERA5 Actuals for {name}...")
        fc_raw = _fetch_in_chunks(om.fetch_historical_forecast_hourly, lat, lon, start_date, end_date)
        act_raw = _fetch_in_chunks(om.fetch_historical_hourly, lat, lon, start_date, end_date)

        fc_clean, _ = clean_weather_dataframe(fc_raw, freq="1h")
        act_clean, _ = clean_weather_dataframe(act_raw, freq="1h")

        feat_df = build_residual_features(fc_clean, lat=lat, lon=lon)
        merged = feat_df.merge(
            act_clean[["timestamp", "temperature_2m", "precipitation", "wind_speed_10m"]],
            on="timestamp",
            suffixes=("", "_actual"),
        )
        frames.append(merged)

    return pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def train_all_global_residuals(start_date: str = "2025-01-01", end_date: str = "2026-11-30"):
    full_df = build_global_dataset(start_date, end_date)
    ignore_cols = {"timestamp", "temperature_2m_actual", "precipitation_actual", "wind_speed_10m_actual"}
    feature_cols = [c for c in full_df.columns if c not in ignore_cols]

    split_idx = int(len(full_df) * 0.85)
    X_train = full_df[feature_cols].iloc[:split_idx]
    X_test = full_df[feature_cols].iloc[split_idx:]

    for target_var in ["temperature_2m", "precipitation", "wind_speed_10m"]:
        y_residual = full_df[f"{target_var}_actual"] - full_df[target_var]
        y_train = y_residual.iloc[:split_idx]
        y_test_actual = full_df[f"{target_var}_actual"].iloc[split_idx:]
        raw_test = full_df[target_var].iloc[split_idx:]

        models = {}
        for q_name, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=350,
                learning_rate=0.05,
                num_leaves=31,
                force_col_wise=True,
                random_state=42,
            )
            model.fit(X_train, y_train)
            models[q_name] = model

        pred_corrected = raw_test + models["p50"].predict(X_test)
        if target_var != "temperature_2m":
            pred_corrected = pred_corrected.clip(lower=0.0)

        raw_mae = round(float(mean_absolute_error(y_test_actual, raw_test)), 3)
        ml_mae = round(float(mean_absolute_error(y_test_actual, pred_corrected)), 3)
        importances = dict(zip(feature_cols, models["p50"].feature_importances_.tolist()))

        out_path = ARTIFACTS_DIR / f"global_residual_{target_var}.joblib"
        joblib.dump(
            {
                "models": models,
                "feature_cols": feature_cols,
                "target_var": target_var,
                "raw_mae": raw_mae,
                "mae": ml_mae,
                "importances": importances,
            },
            out_path,
        )
        print(f"[{target_var}] Saved {out_path} | Raw Open-Meteo MAE: {raw_mae} -> ML Corrected MAE: {ml_mae}")