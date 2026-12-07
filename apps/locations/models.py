from django.db import models


class Region(models.Model):
    name = models.CharField(max_length=120, unique=True)
    south = models.FloatField()
    west = models.FloatField()
    north = models.FloatField()
    east = models.FloatField()

    def bounding_box(self):
        return [self.south, self.west, self.north, self.east]

    def __str__(self):
        return self.name


class MonitoringPoint(models.Model):
    name = models.CharField(max_length=120)
    region = models.ForeignKey(Region, on_delete=models.CASCADE, related_name="points", null=True, blank=True)
    latitude = models.FloatField()
    longitude = models.FloatField()
    elevation = models.FloatField(null=True, blank=True)

    class Meta:
        unique_together = ("latitude", "longitude")

    def __str__(self):
        return f"{self.name} ({self.latitude:.3f}, {self.longitude:.3f})"
