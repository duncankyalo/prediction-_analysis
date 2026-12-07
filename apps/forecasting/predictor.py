from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from apps.analytics.features import build_residual_features

ARTIFACTS_DIR = Path("ml_artifacts")


def apply_global_residual_ml(forecast_df: pd.DataFrame, lat: float, lon: float, target_var: str) -> tuple[pd.DataFrame, float | None, dict | None]:
    feat_df = build_residual_features(forecast_df, lat=lat, lon=lon)
    raw_vals = feat_df[target_var].to_numpy(dtype=float)

    artifact_path = ARTIFACTS_DIR / f"global_residual_{target_var}.joblib"
    if artifact_path.exists():
        bundle = joblib.load(artifact_path)
        X = feat_df[bundle["feature_cols"]]
        p10 = raw_vals + bundle["models"]["p10"].predict(X)
        p50 = raw_vals + bundle["models"]["p50"].predict(X)
        p90 = raw_vals + bundle["models"]["p90"].predict(X)
        mae = bundle["mae"]
        importances = bundle["importances"]
    else:
        spread = np.maximum(0.5, 0.1 * np.abs(raw_vals))
        p10, p50, p90 = raw_vals - spread, raw_vals, raw_vals + spread
        mae, importances = None, None

    if target_var != "temperature_2m":
        p10 = np.clip(p10, 0.0, None)
        p50 = np.clip(p50, 0.0, None)
        p90 = np.clip(p90, 0.0, None)

    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    out = pd.DataFrame({
        "timestamp": feat_df["timestamp"],
        "raw": raw_vals,
        "p10": stacked[0],
        "p50": stacked[1],
        "p90": stacked[2],
    })
    return out, mae, importances