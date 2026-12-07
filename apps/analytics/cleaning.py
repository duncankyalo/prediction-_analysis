import numpy as np
import pandas as pd


PHYSICAL_BOUNDS = {
    "temperature_2m": (-50.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "precipitation": (0.0, 500.0),
    "wind_speed_10m": (0.0, 200.0),
    "soil_moisture_0_to_7cm": (0.0, 1.0),
    "shortwave_radiation": (0.0, 1400.0),
}


def clean_weather_dataframe(df: pd.DataFrame, freq: str = "1h") -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    # Enforce strict regular time grid
    df = df.asfreq(freq)

    missing_before = int(df.isna().sum().sum())
    outliers_fixed = 0

    # Clip/nullify physically impossible sensor or reanalysis glitches
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        if col in df.columns:
            bad_mask = (df[col] < low) | (df[col] > high)
            outliers_fixed += int(bad_mask.sum())
            df.loc[bad_mask, col] = np.nan

    # Interpolate continuous variables smoothly; fill precipitation gaps with 0
    for col in df.columns:
        if col == "precipitation":
            df[col] = df[col].fillna(0.0)
        else:
            df[col] = df[col].interpolate(method="time", limit=6).ffill().bfill()

    total_cells = max(1, df.shape[0] * df.shape[1])
    valid_pct = round(100.0 * (1.0 - missing_before / total_cells), 2)

    stats = {
        "rows": len(df),
        "missing_interpolated": missing_before,
        "outliers_fixed": outliers_fixed,
        "valid_percentage": valid_pct,
    }
    return df.reset_index(), stats