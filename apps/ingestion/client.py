import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry


class TimeoutCachedSession(requests_cache.CachedSession):
    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", 15)
        return super().request(*args, **kwargs)


class OpenMeteoService:
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
    CLIMATE_URL = "https://climate-api.open-meteo.com/v1/climate"

    HOURLY_VARS = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "wind_speed_10m",
        "soil_moisture_0_to_7cm",
        "shortwave_radiation",
    ]

    def __init__(self, cache_expire_seconds: int = 1800):
        # Memory backend avoids SQLite file-lock deadlocks across Gunicorn threads
        cache_session = TimeoutCachedSession(backend="memory", expire_after=cache_expire_seconds)
        retry_session = retry(cache_session, retries=2, backoff_factor=0.3)
        self.client = openmeteo_requests.Client(session=retry_session)

    def _block_to_dataframe(self, block, variables: list[str]) -> pd.DataFrame:
        data = {
            "timestamp": pd.date_range(
                start=pd.to_datetime(block.Time(), unit="s", utc=True),
                end=pd.to_datetime(block.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=block.Interval()),
                inclusive="left",
            )
        }
        for idx, var in enumerate(variables):
            data[var] = block.Variables(idx).ValuesAsNumpy()
        return pd.DataFrame(data)

    def fetch_historical_hourly(self, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
        params = {"latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date, "hourly": self.HOURLY_VARS}
        res = self.client.weather_api(self.ARCHIVE_URL, params=params)[0]
        return self._block_to_dataframe(res.Hourly(), self.HOURLY_VARS)

    def fetch_historical_forecast_hourly(self, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
        params = {"latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date, "hourly": self.HOURLY_VARS}
        res = self.client.weather_api(self.HISTORICAL_FORECAST_URL, params=params)[0]
        return self._block_to_dataframe(res.Hourly(), self.HOURLY_VARS)

    def fetch_short_term_forecast(self, lat: float, lon: float, past_days: int = 7, forecast_days: int = 16) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": self.HOURLY_VARS,
            "past_days": past_days,
            "forecast_days": forecast_days,
        }
        res = self.client.weather_api(self.FORECAST_URL, params=params)[0]
        return self._block_to_dataframe(res.Hourly(), self.HOURLY_VARS)

    def fetch_seasonal_forecast(self, lat: float, lon: float) -> pd.DataFrame:
        variables = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max"]
        params = {"latitude": lat, "longitude": lon, "daily": variables}
        res = self.client.weather_api(self.SEASONAL_URL, params=params)[0]
        return self._block_to_dataframe(res.Daily(), variables)

    def fetch_climate_projection(self, lat: float, lon: float, start_date: str = "2020-01-01", end_date: str = "2050-12-31") -> pd.DataFrame:
        variables = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"]
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "models": ["CMCC_CM2_VHR4"],
            "daily": variables,
        }
        res = self.client.weather_api(self.CLIMATE_URL, params=params)[0]
        return self._block_to_dataframe(res.Daily(), variables)

    def fetch_spatial_grid(self, lats: list[float], lons: list[float], variable: str, horizon: str):
        if horizon in ("hours", "days"):
            om_var = {"temperature": "temperature_2m", "precipitation": "precipitation", "wind": "wind_speed_10m"}[variable]
            params = {
                "latitude": lats,
                "longitude": lons,
                "hourly": [om_var],
                "forecast_days": 3 if horizon == "hours" else 8,
            }
            responses = self.client.weather_api(self.FORECAST_URL, params=params)
            sample_df = self._block_to_dataframe(responses[0].Hourly(), [om_var])
            step = 6 if horizon == "hours" else 24
            indices = list(range(0, min(len(sample_df), step * 8), step))
            series_list = [self._block_to_dataframe(r.Hourly(), [om_var])[om_var].fillna(0).values for r in responses]
        elif horizon == "seasonal":
            om_var = {"temperature": "temperature_2m_mean", "precipitation": "precipitation_sum", "wind": "wind_speed_10m_max"}[variable]
            params = {"latitude": lats, "longitude": lons, "daily": [om_var]}
            responses = self.client.weather_api(self.SEASONAL_URL, params=params)
            sample_df = self._block_to_dataframe(responses[0].Daily(), [om_var])
            indices = list(range(0, len(sample_df), max(1, len(sample_df) // 8)))[:8]
            series_list = [self._block_to_dataframe(r.Daily(), [om_var])[om_var].fillna(0).values for r in responses]
        else:
            om_var = {"temperature": "temperature_2m_mean", "precipitation": "precipitation_sum", "wind": "wind_speed_10m_mean"}[variable]
            params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": "2026-01-01",
                "end_date": "2050-12-31",
                "models": ["CMCC_CM2_VHR4"],
                "daily": [om_var],
            }
            responses = self.client.weather_api(self.CLIMATE_URL, params=params)
            sample_df = self._block_to_dataframe(responses[0].Daily(), [om_var])
            sample_df["year"] = sample_df["timestamp"].dt.year
            indices = sample_df.groupby("year").head(1).index.tolist()[::3][:8]
            series_list = [self._block_to_dataframe(r.Daily(), [om_var])[om_var].fillna(0).values for r in responses]

        timestamps = sample_df["timestamp"].iloc[indices].reset_index(drop=True)
        frames_matrix = [[float(s[idx]) for s in series_list] for idx in indices]
        return timestamps, frames_matrix