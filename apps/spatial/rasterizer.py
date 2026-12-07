from pathlib import Path
import numpy as np
import rasterio
from django.conf import settings
import matplotlib
from PIL import Image
from rasterio.transform import from_bounds
from scipy.interpolate import griddata


def build_grid_coordinates(south: float, west: float, north: float, east: float, n_lat: int = 10, n_lon: int = 10):
    """Generates a regular lat/lon sampling mesh (10x10 = 100 points per API call)."""
    lats = np.linspace(south, north, n_lat)
    lons = np.linspace(west, east, n_lon)
    lon_mesh, lat_mesh = np.meshgrid(lons, lats)
    return lat_mesh.ravel().tolist(), lon_mesh.ravel().tolist()


def interpolate_and_save_raster(
    lats: list[float],
    lons: list[float],
    values: list[float],
    bbox: tuple[float, float, float, float],
    filename_stem: str,
    variable: str = "temperature_2m",
    resolution: int = 200,
) -> dict:
    """
    Interpolates scattered/grid point values into:
      1) North-up RGBA PNG overlay for Leaflet
      2) EPSG:4326 GeoTIFF for GIS export
    """
    south, west, north, east = bbox

    # North-to-south rows, West-to-east cols (matches PNG & GeoTIFF top-left origin)
    grid_lon = np.linspace(west, east, resolution)
    grid_lat = np.linspace(north, south, resolution)
    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)

    points = np.column_stack([lons, lats])
    vals = np.array(values, dtype=np.float32)

    # Cubic interpolation, falling back to nearest-neighbor at edges to avoid NaNs
    grid_z = griddata(points, vals, (lon_2d, lat_2d), method="cubic")
    nan_mask = np.isnan(grid_z)
    if nan_mask.any():
        grid_nearest = griddata(points, vals, (lon_2d, lat_2d), method="nearest")
        grid_z[nan_mask] = grid_nearest[nan_mask]

    vmin, vmax = float(np.nanmin(grid_z)), float(np.nanmax(grid_z))
    denom = (vmax - vmin) if (vmax - vmin) > 1e-6 else 1.0
    norm = np.clip((grid_z - vmin) / denom, 0.0, 1.0)

    # 1. Save Transparent PNG
    cmap = matplotlib.colormaps["YlGnBu" if variable == "precipitation" else "RdYlBu_r"]
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = 185  # Semi-transparent overlay

    png_rel = Path("rasters/png") / f"{filename_stem}.png"
    png_abs = Path(settings.MEDIA_ROOT) / png_rel
    png_abs.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(png_abs, format="PNG")

    # 2. Save GeoTIFF (EPSG:4326)
    tif_rel = Path("rasters/tif") / f"{filename_stem}.tif"
    tif_abs = Path(settings.MEDIA_ROOT) / tif_rel
    tif_abs.parent.mkdir(parents=True, exist_ok=True)

    transform = from_bounds(west, south, east, north, resolution, resolution)
    with rasterio.open(
        tif_abs,
        "w",
        driver="GTiff",
        height=resolution,
        width=resolution,
        count=1,
        dtype=grid_z.dtype,
        crs="EPSG:4326",
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(grid_z, 1)

    return {
        "png_rel": str(png_rel),
        "tif_rel": str(tif_rel),
        "vmin": round(vmin, 2),
        "vmax": round(vmax, 2),
    }