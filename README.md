# AeroCast ML — Multi-Horizon Weather Analytics & Spatial Forecasting

A Django-based weather analytics, machine learning bias-correction, and geospatial visualization platform powered by **Open-Meteo**, **LightGBM Quantile Regression**, **Leaflet**, and **Plotly.js**.

Users can search **any city or coordinate worldwide** (or click anywhere on the interactive map) to inspect cleaned historical series, live Open-Meteo forecasts, ML residual-corrected probabilistic projections (**P10 / P50 / P90**), and animated spatial weather rasters across four time horizons:
* **Hours (48h)** — Hourly short-term forecasts
* **Days (16d)** — Daily aggregated medium-range forecasts
* **Weeks–Months** — Seasonal ensemble outlooks (up to ~9 months)
* **Years (to 2050)** — CMIP6 multi-model climate projections

---

## Project Structure

```text
aerocast_ml/
├── manage.py
├── README.md
├── requirements.txt
├── db.sqlite3                                # Local DB (or PostgreSQL + PostGIS in production)
├── .openmeteo_cache.sqlite                   # Cached Open-Meteo FlatBuffer API responses
│
├── aerocast_ml/                              # Core Django project configuration
│   ├── __init__.py                           # Loads Celery app on Django startup
│   ├── celery.py                             # Celery worker & Celery Beat schedule
│   ├── settings.py                           # INSTALLED_APPS, TEMPLATES, MEDIA, Celery config
│   ├── urls.py                               # Root URL router & media serving
│   ├── wsgi.py
│   └── asgi.py
│
├── apps/                                     # Modular Django applications
│   ├── __init__.py
│   │
│   ├── locations/                            # Geographic regions & monitoring points
│   │   ├── apps.py
│   │   └── models.py                         # Region (bounding box), MonitoringPoint
│   │
│   ├── ingestion/                            # Open-Meteo API sourcing & background sync
│   │   ├── apps.py
│   │   ├── client.py                         # OpenMeteoService (Archive, Hist. Forecast, Forecast, Seasonal, CMIP6, Spatial Grid)
│   │   ├── models.py                         # WeatherRecord (actuals, raw forecasts, ML predictions)
│   │   └── tasks.py                          # Celery tasks: sync_point_and_predict, generate_region_rasters
│   │
│   ├── analytics/                            # Data cleaning & feature engineering
│   │   ├── apps.py
│   │   ├── cleaning.py                       # UTC alignment, physical bounds filtering, gap interpolation
│   │   └── features.py                       # Cyclical time, spatial coords, dewpoint spread, rolling stats
│   │
│   ├── forecasting/                          # ML training & residual quantile inference
│   │   ├── apps.py
│   │   ├── train_short_term.py               # Single-location LightGBM quantile trainer
│   │   ├── train_global_residual.py          # Multi-city global residual trainer (actual_era5 - raw_forecast)
│   │   └── predictor.py                      # Loads .joblib bundles & applies P10/P50/P90 bias correction
│   │
│   ├── spatial/                              # Geospatial grid interpolation & raster generation
│   │   ├── apps.py
│   │   ├── models.py                         # RasterLayer metadata (PNG overlay + GeoTIFF paths)
│   │   └── rasterizer.py                     # scipy.interpolate.griddata -> PNG & EPSG:4326 GeoTIFF (rasterio)
│   │
│   └── dashboard/                            # Web UI & JSON endpoints
│       ├── apps.py
│       ├── urls.py                           # /, /api/geocode/, /api/timeseries/, /api/raster/
│       └── views.py                          # Renders dashboard & serves live ML + raster APIs
│
├── templates/
│   └── dashboard/
│       └── index.html                        # Tailwind CSS + Leaflet (Esri Dark Gray) + Plotly.js UI
│
├── media/
│   └── rasters/                              # Generated PNG overlays & downloadable GeoTIFFs
│       ├── png/
│       └── tif/
│
└── ml_artifacts/                             # Saved trained LightGBM model bundles
    ├── global_residual_temperature_2m.joblib
    ├── global_residual_precipitation.joblib
    └── global_residual_wind_speed_10m.joblib
