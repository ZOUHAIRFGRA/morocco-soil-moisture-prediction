from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import geopandas as gpd
from shapely.geometry import Point


def km_to_deg_lat(km: float) -> float:
    return km / 110.574


def km_to_deg_lon(km: float, lat_deg: float) -> float:
    return km / (111.320 * math.cos(math.radians(lat_deg)))


def build_grid_points(boundary: gpd.GeoDataFrame, spacing_km: float) -> gpd.GeoDataFrame:
    boundary = boundary.to_crs("EPSG:4326")
    geom = boundary.unary_union
    minx, miny, maxx, maxy = geom.bounds
    mid_lat = (miny + maxy) / 2
    step_lat = km_to_deg_lat(spacing_km)
    step_lon = km_to_deg_lon(spacing_km, mid_lat)

    points = []
    y = miny
    while y <= maxy:
        x = minx
        while x <= maxx:
            pt = Point(x, y)
            if geom.contains(pt):
                points.append(pt)
            x += step_lon
        y += step_lat

    gdf = gpd.GeoDataFrame(geometry=points, crs="EPSG:4326")
    gdf["point_id"] = [f"p_{i}" for i in range(len(gdf))]
    gdf["lon"] = gdf.geometry.x
    gdf["lat"] = gdf.geometry.y
    return gdf


def load_or_create_grid(
    boundary: gpd.GeoDataFrame,
    spacing_km: float,
    out_path: Path,
) -> gpd.GeoDataFrame:
    if out_path.exists():
        return gpd.read_file(out_path)

    grid = build_grid_points(boundary, spacing_km)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.to_file(out_path, driver="GeoJSON")
    return grid
