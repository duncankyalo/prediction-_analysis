import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
import tempfile
from pathlib import Path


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
        cache_path = str(Path(tempfile.gettempdir()) / "openmeteo_cache")
        cache_session = requests_cache.CachedSession(cache_path, expire_after=cache_expire_seconds)
        retry_session = retry(cache_session, retries=5, backoff_factor=0.3)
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
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": self.HOURLY_VARS,
        }
        res = self.client.weather_api(self.ARCHIVE_URL, params=params)[0]
        return self._block_to_dataframe(res.Hourly(), self.HOURLY_VARS)

    def fetch_historical_forecast_hourly(self, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": self.HOURLY_VARS,
        }
        res = self.client.weather_api(self.HISTORICAL_FORECAST_URL, params=params)[0]
        return self._block_to_dataframe(res.Hourly(), self.HOURLY_VARS)

    def fetch_short_term_forecast(self, lat: float, lon: float, forecast_days: int = 16, past_days: int = 7) -> pd.DataFrame:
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

    def fetch_climate_projection(self, lat: float, lon: float, start_date="2015-01-01", end_date="2050-12-31") -> pd.DataFrame:
        variables = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"]
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "models": ["CMCC_CM2_VHR4", "EC_Earth3P_HR"],
            "daily": variables,
        }
        responses = self.client.weather_api(self.CLIMATE_URL, params=params)
        dfs = [self._block_to_dataframe(r.Daily(), variables) for r in responses]
        return pd.concat(dfs).groupby("timestamp", as_index=False).mean()

    def fetch_grid_hourly(self, lats: list[float], lons: list[float], variable: str, forecast_days: int = 3) -> tuple[pd.DatetimeIndex, list]:
        params = {
            "latitude": lats,
            "longitude": lons,
            "hourly": [variable],
            "forecast_days": forecast_days,
        }
        responses = self.client.weather_api(self.FORECAST_URL, params=params)
        sample_df = self._block_to_dataframe(responses[0].Hourly(), [variable])
        grid_series = [self._block_to_dataframe(r.Hourly(), [variable])[variable].to_numpy() for r in responses]
        return sample_df["timestamp"], list(zip(*grid_series))