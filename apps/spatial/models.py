from django.db import models

from apps.locations.models import Region


class RasterLayer(models.Model):
    region = models.ForeignKey(Region, on_delete=models.CASCADE, related_name="rasters")
    variable = models.CharField(max_length=50)     # temperature_2m, precipitation, etc.
    horizon = models.CharField(max_length=20)      # hours | days | seasonal | climate
    valid_time = models.DateTimeField(db_index=True)

    png_file = models.ImageField(upload_to="rasters/png/")
    geotiff_file = models.FileField(upload_to="rasters/tif/", null=True, blank=True)

    min_value = models.FloatField()
    max_value = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["valid_time"]
        unique_together = ("region", "variable", "horizon", "valid_time")