import numpy as np
import pandas as pd


def build_residual_features(df: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    df = df.copy().sort_values("timestamp")
    ts = pd.to_datetime(df["timestamp"], utc=True)

    df["latitude"] = float(lat)
    df["abs_latitude"] = abs(float(lat))
    df["longitude"] = float(lon)

    hour = ts.dt.hour
    doy = ts.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    df["temp_roll_mean_24h"] = df["temperature_2m"].rolling(24, min_periods=1).mean()
    df["temp_roll_std_24h"] = df["temperature_2m"].rolling(24, min_periods=1).std().fillna(0.0)
    df["precip_roll_sum_24h"] = df["precipitation"].rolling(24, min_periods=1).sum()
    df["wind_roll_mean_24h"] = df["wind_speed_10m"].rolling(24, min_periods=1).mean()
    df["dewpoint_spread"] = df["temperature_2m"] - df["dew_point_2m"]

    return df.ffill().bfill().fillna(0.0).reset_index(drop=True)


def build_ml_features(df: pd.DataFrame, target_col: str = "temperature_2m") -> pd.DataFrame:
    df = df.copy().sort_values("timestamp")
    ts = df["timestamp"]

    hour = ts.dt.hour
    doy = ts.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    for lag in [1, 3, 6, 24, 72]:
        df[f"{target_col}_lag_{lag}h"] = df[target_col].shift(lag)

    df[f"{target_col}_roll_mean_24h"] = df[target_col].rolling(24).mean()
    df[f"{target_col}_roll_std_24h"] = df[target_col].rolling(24).std()
    df["precip_roll_sum_24h"] = df["precipitation"].rolling(24).sum() if "precipitation" in df else 0.0

    if "temperature_2m" in df and "dew_point_2m" in df:
        df["dewpoint_spread"] = df["temperature_2m"] - df["dew_point_2m"]

    return df.dropna().reset_index(drop=True)