from django.db import models

from apps.locations.models import MonitoringPoint


class WeatherRecord(models.Model):
    SOURCE_CHOICES = [
        ("era5_actual", "Historical Actual (ERA5)"),
        ("forecast_raw", "Open-Meteo Forecast"),
        ("seasonal_raw", "Open-Meteo Seasonal"),
        ("climate_cmip6", "CMIP6 Climate Projection"),
        ("ml_prediction", "ML Corrected Forecast"),
    ]

    HORIZON_CHOICES = [
        ("hours", "Hourly"),
        ("days", "Daily"),
        ("seasonal", "Seasonal"),
        ("climate", "Climate (Multi-Year)"),
    ]

    point = models.ForeignKey(MonitoringPoint, on_delete=models.CASCADE, related_name="records")
    timestamp = models.DateTimeField(db_index=True)
    source = models.CharField(max_length=20, choices=SOURCE_CHOICES, db_index=True)
    horizon = models.CharField(max_length=16, choices=HORIZON_CHOICES, default="hours")

    # Core meteorological variables
    temperature_2m = models.FloatField(null=True, blank=True)
    relative_humidity_2m = models.FloatField(null=True, blank=True)
    dew_point_2m = models.FloatField(null=True, blank=True)
    precipitation = models.FloatField(null=True, blank=True)
    wind_speed_10m = models.FloatField(null=True, blank=True)
    soil_moisture_0_to_7cm = models.FloatField(null=True, blank=True)
    shortwave_radiation = models.FloatField(null=True, blank=True)

    # Probabilistic ML outputs (populated when source == "ml_prediction")
    pred_p10 = models.FloatField(null=True, blank=True)
    pred_p50 = models.FloatField(null=True, blank=True)
    pred_p90 = models.FloatField(null=True, blank=True)

    is_cleaned = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("point", "timestamp", "source", "horizon")
        indexes = [
            models.Index(fields=["point", "source", "horizon", "timestamp"]),
        ]
