import os
from celery import Celery
from celery.schedules import crontab

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "aerocast_ml.settings")

app = Celery("aerocast_ml")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()

app.conf.beat_schedule = {
    "sync-openmeteo-hourly": {
        "task": "apps.ingestion.tasks.run_full_pipeline",
        "schedule": crontab(minute=10, hour="*/3"),  # Every 3 hours
    },
}