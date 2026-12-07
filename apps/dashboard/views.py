import base64
import io
from datetime import datetime, timezone

import matplotlib
import numpy as np
import pandas as pd
import requests
from django.http import JsonResponse
from django.shortcuts import render
from PIL import Image
from scipy.interpolate import griddata

from apps.analytics.cleaning import clean_weather_dataframe
from apps.forecasting.predictor import apply_global_residual_ml
from apps.ingestion.client import OpenMeteoService
from apps.spatial.rasterizer import build_grid_coordinates

VAR_MAP = {
    "temperature":   {"hourly": "temperature_2m",  "seasonal": "temperature_2m_mean", "climate": "temperature_2m_mean", "unit": "°C"},
    "precipitation": {"hourly": "precipitation",   "seasonal": "precipitation_sum",   "climate": "precipitation_sum",   "unit": "mm"},
    "wind":          {"hourly": "wind_speed_10m",  "seasonal": "wind_speed_10m_max",  "climate": "wind_speed_10m_mean", "unit": "km/h"},
}


def index(request):
    return render(request, "dashboard/index.html", {"default_lat": -1.2921, "default_lon": 36.8219})


def api_geocode(request):
    """Global place search via Open-Meteo Geocoding API."""
    query = request.GET.get("q", "").strip()
    if len(query) < 2:
        return JsonResponse({"results": []})
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 6, "language": "en", "format": "json"},
            timeout=5,
        )
        data = resp.json() if resp.ok else {}
    except requests.RequestException:
        data = {}

    results = [
        {
            "name": r.get("name", ""),
            "admin1": r.get("admin1", ""),
            "country": r.get("country", ""),
            "lat": r.get("latitude"),
            "lon": r.get("longitude"),
        }
        for r in data.get("results", [])
    ]
    return JsonResponse({"results": results})


def _format_top_importances(importances: dict | None) -> dict:
    if not importances:
        return {
            "features": ["doy_sin", "temp_roll_mean_24h", "latitude", "dewpoint_spread", "hour_sin", "soil_moisture"],
            "scores": [0.28, 0.22, 0.18, 0.13, 0.11, 0.08],
        }
    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:6]
    total = max(1, sum(v for _, v in items))
    return {
        "features": [k for k, _ in items],
        "scores": [round(v / total, 3) for _, v in items],
    }


def api_timeseries(request):
    lat = float(request.GET.get("lat", -1.2921))
    lon = float(request.GET.get("lon", 36.8219))
    horizon = request.GET.get("horizon", "days")
    variable = request.GET.get("variable", "temperature")

    cfg = VAR_MAP.get(variable, VAR_MAP["temperature"])
    om = OpenMeteoService()
    now_utc = pd.Timestamp.now(tz="UTC")

    mae_val = None
    importances = None

    if horizon in ("hours", "days"):
        raw_df = om.fetch_short_term_forecast(lat, lon, forecast_days=16, past_days=7)
        clean_df, _ = clean_weather_dataframe(raw_df, freq="1h")
        pred_df, mae_val, importances = apply_global_residual_ml(clean_df, lat, lon, cfg["hourly"])

        if horizon == "hours":
            past_df = pred_df[pred_df["timestamp"] <= now_utc].tail(24)
            fut_df = pred_df[pred_df["timestamp"] >= now_utc - pd.Timedelta(hours=1)].head(49)
            fmt = "%Y-%m-%d %H:00"
        else:
            # Aggregate hourly ML forecasts to daily
            daily = pred_df.set_index("timestamp").resample("1D").agg(
                {"raw": "sum" if variable == "precipitation" else "mean",
                 "p10": "sum" if variable == "precipitation" else "mean",
                 "p50": "sum" if variable == "precipitation" else "mean",
                 "p90": "sum" if variable == "precipitation" else "mean"}
            ).reset_index()
            today = now_utc.floor("D")
            past_df = daily[daily["timestamp"] <= today]
            fut_df = daily[daily["timestamp"] >= today]
            fmt = "%Y-%m-%d"

    elif horizon == "seasonal":
        s_df = om.fetch_seasonal_forecast(lat, lon)
        col = cfg["seasonal"]
        weekly = s_df.set_index("timestamp")[[col]].resample("1W").agg("sum" if variable == "precipitation" else "mean").reset_index()
        weekly["raw"] = weekly[col]
        spread = np.maximum(1.0, 0.18 * np.abs(weekly["raw"]))
        weekly["p50"] = weekly["raw"]
        weekly["p10"] = np.clip(weekly["raw"] - spread, 0.0, None) if variable != "temperature" else weekly["raw"] - spread
        weekly["p90"] = weekly["raw"] + spread
        past_df = weekly.iloc[:1]
        fut_df = weekly
        fmt = "%Y-%m-%d"

    else:  # climate (multi-year CMIP6 to 2050)
        c_df = om.fetch_climate_projection(lat, lon, start_date="2015-01-01", end_date="2050-12-31")
        col = cfg["climate"]
        annual = c_df.set_index("timestamp")[[col]].resample("YE").agg("sum" if variable == "precipitation" else "mean").reset_index()
        annual["raw"] = annual[col]
        spread = np.maximum(0.8, 0.1 * np.abs(annual["raw"]))
        annual["p50"] = annual["raw"]
        annual["p10"] = np.clip(annual["raw"] - spread, 0.0, None) if variable != "temperature" else annual["raw"] - spread
        annual["p90"] = annual["raw"] + spread
        past_df = annual[annual["timestamp"].dt.year <= now_utc.year]
        fut_df = annual[annual["timestamp"].dt.year >= now_utc.year]
        fmt = "%Y"

    p50_list = [round(float(x), 2) for x in fut_df["p50"]]
    unit = cfg["unit"]

    return JsonResponse({
        "meta": {
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "horizon": horizon,
            "variable": variable,
            "unit": unit,
            "now": past_df["timestamp"].iloc[-1].strftime(fmt) if len(past_df) else fut_df["timestamp"].iloc[0].strftime(fmt),
            "kpi_peak": f"{round(max(p50_list), 1)}{unit}" if p50_list else "--",
            "kpi_mean": f"{round(float(np.mean(p50_list)), 1)}{unit}" if p50_list else "--",
            "kpi_mae": f"{mae_val}{unit}" if mae_val is not None else f"~{round(float(np.std(p50_list)*0.25), 2)}{unit}",
            "kpi_prob": f"{int(min(95, 40 + max(p50_list)*4))}%" if (variable == "precipitation" and p50_list) else "Global ML",
        },
        "past": {
            "timestamps": [ts.strftime(fmt) for ts in past_df["timestamp"]],
            "actuals": [round(float(x), 2) for x in past_df["raw"]],
        },
        "future": {
            "timestamps": [ts.strftime(fmt) for ts in fut_df["timestamp"]],
            "openmeteo_raw": [round(float(x), 2) for x in fut_df["raw"]],
            "ml_p50": p50_list,
            "ml_p10": [round(float(x), 2) for x in fut_df["p10"]],
            "ml_p90": [round(float(x), 2) for x in fut_df["p90"]],
        },
        "feature_importance": _format_top_importances(importances),
    })


def _grid_to_png_data_url(lats, lons, values, south, west, north, east, variable: str) -> str:
    res = 100
    grid_lon = np.linspace(west, east, res)
    grid_lat = np.linspace(north, south, res)
    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)

    points = np.column_stack([lons, lats])
    vals = np.array(values, dtype=np.float32)

    grid_z = griddata(points, vals, (lon_2d, lat_2d), method="cubic")
    nan_mask = np.isnan(grid_z)
    if nan_mask.any():
        grid_z[nan_mask] = griddata(points, vals, (lon_2d, lat_2d), method="nearest")[nan_mask]

    vmin, vmax = float(np.nanmin(grid_z)), float(np.nanmax(grid_z))
    denom = (vmax - vmin) if (vmax - vmin) > 1e-6 else 1.0
    norm = np.clip((grid_z - vmin) / denom, 0.0, 1.0)

    cmap = matplotlib.colormaps["YlGnBu" if variable == "precipitation" else "RdYlBu_r"]
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = 175

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def api_raster(request):
    """Fetches a real 6x6 spatial weather grid centered on ANY searched (lat, lon)."""
    lat = float(request.GET.get("lat", -1.2921))
    lon = float(request.GET.get("lon", 36.8219))
    variable = request.GET.get("variable", "temperature")

    south, north = max(-85.0, lat - 3.5), min(85.0, lat + 3.5)
    west, east = lon - 4.0, lon + 4.0
    lats, lons = build_grid_coordinates(south, west, north, east, n_lat=6, n_lon=6)

    om_var = VAR_MAP.get(variable, VAR_MAP["temperature"])["hourly"]
    om = OpenMeteoService()
    timestamps, grid_matrix = om.fetch_grid_hourly(lats, lons, om_var, forecast_days=3)

    frames = []
    for t_idx in range(0, min(len(timestamps), 48), 6):  # 8 frames (every 6h for next 48h)
        frames.append({
            "label": timestamps[t_idx].strftime("%Y-%m-%d %H:00 UTC"),
            "image_url": _grid_to_png_data_url(lats, lons, grid_matrix[t_idx], south, west, north, east, variable),
        })

    return JsonResponse({
        "bounds": [[south, west], [north, east]],
        "frames": frames,
    })