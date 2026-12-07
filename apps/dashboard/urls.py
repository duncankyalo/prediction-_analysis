from django.urls import path
from . import views

app_name = "dashboard"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/timeseries/", views.api_timeseries, name="api_timeseries"),
    path("api/raster/", views.api_raster, name="api_raster"),
]