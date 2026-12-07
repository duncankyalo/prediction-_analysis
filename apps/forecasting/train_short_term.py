from pathlib import Path
import joblib
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from apps.ingestion.client import OpenMeteoService
from apps.analytics.cleaning import clean_weather_dataframe
from apps.analytics.features import build_ml_features

ARTIFACTS_DIR = Path("ml_artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def train_quantile_model(
    lat: float = -1.2921,
    lon: float = 36.8219,
    start_date: str = "2022-01-01",
    end_date: str = "2026-11-30",
    target_col: str = "temperature_2m",
    lead_hours: int = 24,
):
    # 1. Fetch & Clean Historical ERA5 data
    om = OpenMeteoService()
    raw_df = om.fetch_historical_hourly(lat, lon, start_date, end_date)
    clean_df, clean_stats = clean_weather_dataframe(raw_df, freq="1h")

    # 2. Engineer features and create future target shifted by lead_hours
    feat_df = build_ml_features(clean_df, target_col=target_col)
    feat_df["target_future"] = feat_df[target_col].shift(-lead_hours)
    feat_df = feat_df.dropna().reset_index(drop=True)

    feature_cols = [c for c in feat_df.columns if c not in ("timestamp", "target_future")]
    X = feat_df[feature_cols]
    y = feat_df["target_future"]

    # 3. Time-ordered train/test split (no random shuffle to prevent data leakage!)
    split_idx = int(len(feat_df) * 0.85)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {}
    for q_name, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
        )
        model.fit(X_train, y_train)
        models[q_name] = model

    # 4. Evaluate median (P50) backtest MAE
    preds_p50 = models["p50"].predict(X_test)
    mae = round(float(mean_absolute_error(y_test, preds_p50)), 3)

    # Extract feature importances for the dashboard right-hand chart
    importances = dict(zip(feature_cols, models["p50"].feature_importances_.tolist()))

    artifact = {
        "models": models,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "lead_hours": lead_hours,
        "mae": mae,
        "importances": importances,
        "clean_stats": clean_stats,
    }

    out_path = ARTIFACTS_DIR / f"lgbm_{target_col}_{lead_hours}h.joblib"
    joblib.dump(artifact, out_path)
    print(f"Saved {out_path} | Backtest MAE: {mae} | Cleaning: {clean_stats}")
    return artifact