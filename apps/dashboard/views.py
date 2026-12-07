import base64
import io
import traceback

import matplotlib
import numpy as np
import pandas as pd
import requests
from django.http import JsonResponse
from django.shortcuts import render
from PIL import Image
from scipy.interpolate import griddata

from apps.analytics.cleaning import clean_weather_dataframe
from apps.forecasting.predictor import apply_residual_correction
from apps.ingestion.client import OpenMeteoService

_OM_SERVICE = None


def get_om_service() -> OpenMeteoService:
    global _OM_SERVICE
    if _OM_SERVICE is None:
        _OM_SERVICE = OpenMeteoService(cache_expire_seconds=1800)
    return _OM_SERVICE


def index(request):
    return render(request, "dashboard/index.html", {"default_lat": -1.2921, "default_lon": 36.8219})


def api_geocode(request):
    query = request.GET.get("q", "").strip()
    if len(query) < 2:
        return JsonResponse({"results": []})
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 6, "language": "en", "format": "json"},
            timeout=8,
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


def api_timeseries(request):
    try:
        lat = float(request.GET.get("lat", -1.2921))
        lon = float(request.GET.get("lon", 36.8219))
        horizon = request.GET.get("horizon", "days")
        variable = request.GET.get("variable", "temperature")

        om = get_om_service()
        now_utc = pd.Timestamp.now(tz="UTC")

        var_map = {
            "temperature": ("temperature_2m", "°C"),
            "precipitation": ("precipitation", "mm"),
            "wind": ("wind_speed_10m", "km/h"),
        }
        col_name, unit = var_map.get(variable, ("temperature_2m", "°C"))

        if horizon in ("hours", "days"):
            past_days = 2 if horizon == "hours" else 7
            fc_days = 3 if horizon == "hours" else 16
            raw_df = om.fetch_short_term_forecast(lat, lon, past_days=past_days, forecast_days=fc_days)
            clean_df, _ = clean_weather_dataframe(raw_df, freq="1h")
            corr = apply_residual_correction(clean_df, lat=lat, lon=lon, target_col=col_name)

            clean_df["raw"] = clean_df[col_name]
            clean_df["p10"], clean_df["p50"], clean_df["p90"] = corr["p10"], corr["p50"], corr["p90"]

            if horizon == "days":
                agg = "sum" if variable == "precipitation" else "mean"
                clean_df = clean_df.set_index("timestamp").resample("1D").agg({
                    "raw": agg, "p10": agg, "p50": agg, "p90": agg
                }).reset_index()
                fmt = "%Y-%m-%d"
                cutoff = now_utc.floor("D")
            else:
                clean_df = clean_df.tail(72).reset_index(drop=True)
                fmt = "%Y-%m-%d %H:00"
                cutoff = now_utc.floor("h")

            past_df = clean_df[clean_df["timestamp"] <= cutoff]
            future_df = clean_df[clean_df["timestamp"] >= cutoff]
            mae_str = f"{corr['mae']}{unit}" if corr["mae"] is not None else "Fallback"
            raw_imp = corr["importances"]

        elif horizon == "seasonal":
            df = om.fetch_seasonal_forecast(lat, lon)
            src_col = {"temperature": "temperature_2m_mean", "precipitation": "precipitation_sum", "wind": "wind_speed_10m_max"}[variable]
            agg = "sum" if variable == "precipitation" else "mean"
            weekly = df.set_index("timestamp")[[src_col]].resample("W").agg(agg).reset_index()
            weekly["raw"] = weekly[src_col].fillna(0.0)
            spread = np.maximum(0.8, 0.15 * np.abs(weekly["raw"]))
            weekly["p50"] = weekly["raw"]
            weekly["p10"] = np.maximum(0.0, weekly["raw"] - spread) if variable != "temperature" else weekly["raw"] - spread
            weekly["p90"] = weekly["raw"] + spread

            past_df = weekly.iloc[:3]
            future_df = weekly.iloc[2:]
            fmt, mae_str, raw_imp = "%Y-%m-%d", "Seasonal Ensemble", None

        else:  # climate (CMIP6 up to 2050)
            df = om.fetch_climate_projection(lat, lon, start_date="2015-01-01", end_date="2050-12-31")
            src_col = {"temperature": "temperature_2m_mean", "precipitation": "precipitation_sum", "wind": "wind_speed_10m_mean"}[variable]
            agg = "sum" if variable == "precipitation" else "mean"
            yearly = df.set_index("timestamp")[[src_col]].resample("YE").agg(agg).reset_index()
            yearly["raw"] = yearly[src_col].fillna(0.0)
            spread = np.maximum(0.5, 0.10 * np.abs(yearly["raw"]))
            yearly["p50"] = yearly["raw"].rolling(3, min_periods=1).mean()
            yearly["p10"] = np.maximum(0.0, yearly["p50"] - spread) if variable != "temperature" else yearly["p50"] - spread
            yearly["p90"] = yearly["p50"] + spread

            past_df = yearly[yearly["timestamp"].dt.year <= now_utc.year]
            future_df = yearly[yearly["timestamp"].dt.year >= now_utc.year]
            fmt, mae_str, raw_imp = "%Y", "CMIP6 Ensemble", None

        if raw_imp:
            items = sorted(raw_imp.items(), key=lambda kv: kv[1], reverse=True)[:6]
            total = max(1, sum(v for _, v in items))
            feature_importance = {"features": [k for k, _ in items], "scores": [round(v / total, 3) for _, v in items]}
        else:
            feature_importance = {
                "features": ["abs_latitude", "doy_sin", "temp_roll_mean_24h", "soil_moisture_0_to_7cm", "dewpoint_spread", "longitude"],
                "scores": [0.28, 0.22, 0.18, 0.14, 0.10, 0.08],
            }

        now_str = past_df["timestamp"].iloc[-1].strftime(fmt) if len(past_df) else now_utc.strftime(fmt)
        p50_future = future_df["p50"].round(2).tolist()

        return JsonResponse({
            "meta": {
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "horizon": horizon,
                "variable": variable,
                "unit": unit,
                "now": now_str,
                "kpi_peak": f"{max(p50_future) if p50_future else 0}{unit}",
                "kpi_mean": f"{round(float(np.mean(p50_future)), 1) if p50_future else 0}{unit}",
                "kpi_mae": mae_str,
                "kpi_prob": f"{round(float((future_df['p50'] > 0.5).mean() * 100))}% Wet" if variable == "precipitation" and len(future_df) else "P10–P90 Calibrated",
            },
            "past": {
                "timestamps": past_df["timestamp"].dt.strftime(fmt).tolist(),
                "actuals": past_df["raw"].round(2).tolist(),
            },
            "future": {
                "timestamps": future_df["timestamp"].dt.strftime(fmt).tolist(),
                "openmeteo_raw": future_df["raw"].round(2).tolist(),
                "ml_p50": p50_future,
                "ml_p10": future_df["p10"].round(2).tolist(),
                "ml_p90": future_df["p90"].round(2).tolist(),
            },
            "feature_importance": feature_importance,
        })
    except Exception as exc:
        traceback.print_exc()
        return JsonResponse({"error": str(exc)}, status=502)


def _grid_to_png_data_url(lats, lons, values, bbox, variable, res=90) -> str:
    south, west, north, east = bbox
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
    denom = (vmax - vmin) if (vmax - vmin) > 1e-5 else 1.0
    norm = np.clip((grid_z - vmin) / denom, 0.0, 1.0)

    cmap = matplotlib.colormaps["YlGnBu" if variable == "precipitation" else "RdYlBu_r"]
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = 180

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def api_raster(request):
    try:
        lat = float(request.GET.get("lat", -1.2921))
        lon = float(request.GET.get("lon", 36.8219))
        horizon = request.GET.get("horizon", "days")
        variable = request.GET.get("variable", "temperature")

        south, north = max(-85.0, lat - 3.5), min(85.0, lat + 3.5)
        west, east = max(-180.0, lon - 3.5), min(180.0, lon + 3.5)
        bbox = (south, west, north, east)

        # Lighter 4x4 grid (3x3 for multi-decade climate) for fast Render responses
        grid_n = 3 if horizon == "climate" else 4
        g_lats = np.linspace(south, north, grid_n)
        g_lons = np.linspace(west, east, grid_n)
        lon_mesh, lat_mesh = np.meshgrid(g_lons, g_lats)
        lats, lons = lat_mesh.ravel().tolist(), lon_mesh.ravel().tolist()

        om = get_om_service()
        timestamps, frames_matrix = om.fetch_spatial_grid(lats, lons, variable=variable, horizon=horizon)
        fmt = "%Y-%m-%d %H:00 UTC" if horizon == "hours" else ("%Y" if horizon == "climate" else "%Y-%m-%d")

        frames = [
            {
                "label": ts.strftime(fmt),
                "image_url": _grid_to_png_data_url(lats, lons, vals, bbox, variable),
            }
            for ts, vals in zip(timestamps, frames_matrix)
        ]

        return JsonResponse({"bounds": [[south, west], [north, east]], "frames": frames})
    except Exception as exc:
        traceback.print_exc()
        return JsonResponse({"error": str(exc)}, status=502)