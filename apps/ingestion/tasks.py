from datetime import datetime, timedelta, timezone
from celery import shared_task
import pandas as pd

from apps.analytics.cleaning import clean_weather_dataframe
from apps.analytics.features import build_ml_features
from apps.forecasting.predictor import predict_quantiles
from apps.ingestion.client import OpenMeteoService
from apps.ingestion.models import WeatherRecord
from apps.locations.models import MonitoringPoint, Region
from apps.spatial.models import RasterLayer
from apps.spatial.rasterizer import build_grid_coordinates, interpolate_and_save_raster


@shared_task
def sync_point_and_predict(point_id: int):
    point = MonitoringPoint.objects.get(id=point_id)
    om = OpenMeteoService()
    now_utc = datetime.now(timezone.utc)

    # 1. Fetch recent ERA5 actuals (past 14 days) + 16-day forecast
    start_str = (now_utc - timedelta(days=14)).strftime("%Y-%m-%d")
    end_str = (now_utc - timedelta(days=2)).strftime("%Y-%m-%d")  # ERA5 has ~2-day lag

    hist_df, _ = clean_weather_dataframe(om.fetch_historical_hourly(point.latitude, point.longitude, start_str, end_str))
    fc_df, _ = clean_weather_dataframe(om.fetch_short_term_forecast(point.latitude, point.longitude, forecast_days=16))

    # 2. Save cleaned actuals & raw forecasts into DB
    for df_chunk, src in [(hist_df, "era5_actual"), (fc_df, "forecast_raw")]:
        for row in df_chunk.itertuples(index=False):
            WeatherRecord.objects.update_or_create(
                point=point,
                timestamp=row.timestamp.to_pydatetime(),
                source=src,
                horizon="hours",
                defaults={
                    "temperature_2m": float(row.temperature_2m),
                    "relative_humidity_2m": float(row.relative_humidity_2m),
                    "dew_point_2m": float(row.dew_point_2m),
                    "precipitation": float(row.precipitation),
                    "wind_speed_10m": float(row.wind_speed_10m),
                    "is_cleaned": True,
                },
            )

    # 3. Combine history + forecast window to compute lag features & run ML
    combined = pd.concat([hist_df, fc_df]).drop_duplicates("timestamp").sort_values("timestamp")
    feat_df = build_ml_features(combined, target_col="temperature_2m")

    try:
        preds = predict_quantiles(feat_df, target_col="temperature_2m", lead_hours=24)
        for row in preds.itertuples(index=False):
            target_ts = (row.timestamp + pd.Timedelta(hours=24)).to_pydatetime()
            WeatherRecord.objects.update_or_create(
                point=point,
                timestamp=target_ts,
                source="ml_prediction",
                horizon="hours",
                defaults={
                    "pred_p10": float(row.pred_p10),
                    "pred_p50": float(row.pred_p50),
                    "pred_p90": float(row.pred_p90),
                    "is_cleaned": True,
                },
            )
    except FileNotFoundError:
        pass  # Model not trained yet; raw forecasts still saved


@shared_task
def generate_region_rasters(region_id: int, variable: str = "temperature_2m"):
    region = Region.objects.get(id=region_id)
    lats, lons = build_grid_coordinates(region.south, region.west, region.north, region.east, n_lat=8, n_lon=8)

    om = OpenMeteoService()
    params = {"latitude": lats, "longitude": lons, "hourly": [variable], "forecast_days": 3}
    responses = om.client.weather_api(om.FORECAST_URL, params=params)

    # Extract timestamps from first grid point and matrix of values across all points
    sample_df = om._block_to_dataframe(responses[0].Hourly(), [variable])
    all_series = [om._block_to_dataframe(r.Hourly(), [variable])[variable].values for r in responses]
    grid_matrix = list(zip(*all_series))  # [time_idx][point_idx]

    # Generate raster frames every 6 hours for smooth UI animation
    for t_idx in range(0, len(sample_df), 6):
        valid_ts = sample_df["timestamp"].iloc[t_idx].to_pydatetime()
        stem = f"{region.id}_{variable}_{valid_ts.strftime('%Y%m%d_%H%M')}"
        res = interpolate_and_save_raster(
            lats=lats,
            lons=lons,
            values=list(grid_matrix[t_idx]),
            bbox=(region.south, region.west, region.north, region.east),
            filename_stem=stem,
            variable=variable,
        )
        RasterLayer.objects.update_or_create(
            region=region,
            variable=variable,
            horizon="hours",
            valid_time=valid_ts,
            defaults={
                "png_file": res["png_rel"],
                "geotiff_file": res["tif_rel"],
                "min_value": res["vmin"],
                "max_value": res["vmax"],
            },
        )


@shared_task
def run_full_pipeline():
    for point in MonitoringPoint.objects.all():
        sync_point_and_predict.delay(point.id)
    for region in Region.objects.all():
        generate_region_rasters.delay(region.id, "temperature_2m")
        generate_region_rasters.delay(region.id, "precipitation")