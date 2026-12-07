from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from apps.analytics.features import build_residual_features

ARTIFACTS_DIR = Path("ml_artifacts")


@lru_cache(maxsize=6)
def _load_bundle(path_str: str):
    return joblib.load(path_str)


def apply_residual_correction(forecast_df: pd.DataFrame, lat: float, lon: float, target_col: str) -> dict:
    """
    Applies the global LightGBM residual model to ANY coordinate's Open-Meteo forecast.
    Corrected Forecast = Raw Open-Meteo Forecast + Predicted Quantile Residual.
    """
    feat_df = build_residual_features(forecast_df, lat=lat, lon=lon)
    raw_vals = feat_df[target_col].to_numpy(dtype=float)

    artifact_path = ARTIFACTS_DIR / f"global_residual_{target_col}.joblib"
    if not artifact_path.exists():
        spread = np.maximum(0.5, 0.08 * np.abs(raw_vals))
        p10 = raw_vals - spread
        p90 = raw_vals + spread
        if target_col != "temperature_2m":
            p10 = np.maximum(0.0, p10)
        return {
            "p10": p10,
            "p50": raw_vals,
            "p90": p90,
            "mae": None,
            "importances": None,
        }

    bundle = _load_bundle(str(artifact_path))
    missing = [c for c in bundle["feature_cols"] if c not in feat_df.columns]
    if missing:
        raise ValueError(f"Feature mismatch for {artifact_path.name}: missing {missing}")

    X = feat_df[bundle["feature_cols"]]
    p10 = raw_vals + bundle["models"]["p10"].predict(X)
    p50 = raw_vals + bundle["models"]["p50"].predict(X)
    p90 = raw_vals + bundle["models"]["p90"].predict(X)

    if target_col != "temperature_2m":
        p10 = np.maximum(0.0, p10)
        p50 = np.maximum(0.0, p50)
        p90 = np.maximum(0.0, p90)

    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return {
        "p10": stacked[0],
        "p50": stacked[1],
        "p90": stacked[2],
        "mae": bundle["mae"],
        "importances": bundle["importances"],
    }


def predict_quantiles(feature_df: pd.DataFrame, target_col: str = "temperature_2m", lead_hours: int = 24) -> pd.DataFrame:
    artifact_path = ARTIFACTS_DIR / f"lgbm_{target_col}_{lead_hours}h.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {artifact_path}")

    bundle = _load_bundle(str(artifact_path))
    X = feature_df[bundle["feature_cols"]]

    out = pd.DataFrame({"timestamp": feature_df["timestamp"]})
    out["pred_p10"] = bundle["models"]["p10"].predict(X)
    out["pred_p50"] = bundle["models"]["p50"].predict(X)
    out["pred_p90"] = bundle["models"]["p90"].predict(X)

    out[["pred_p10", "pred_p50", "pred_p90"]] = (
        out[["pred_p10", "pred_p50", "pred_p90"]].apply(lambda r: sorted(r), axis=1, result_type="expand")
    )
    return out