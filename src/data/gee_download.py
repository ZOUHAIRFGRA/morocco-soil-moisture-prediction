from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import ee
import geemap
import geopandas as gpd
from shapely.geometry import shape

from src.config import DATA, PATHS
from src.data.grid import load_or_create_grid


def authenticate_gee() -> None:
    try:
        geemap.ee_initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize()


def _init_ee() -> None:
    try:
        ee.Initialize()
    except Exception:
        try:
            geemap.ee_initialize()
        except Exception:
            ee.Authenticate()
            ee.Initialize()


def _get_morocco_boundary() -> gpd.GeoDataFrame:
    fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(
        ee.Filter.eq("ADM0_NAME", "Morocco")
    )
    geojson = fc.geometry().getInfo()
    geom = shape(geojson)
    return gpd.GeoDataFrame({"name": ["Morocco"]}, geometry=[geom], crs="EPSG:4326")


def _gdf_to_ee_feature_collection(gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    try:
        return geemap.gdf_to_ee(gdf)
    except Exception:
        features = []
        for _, row in gdf.iterrows():
            geom = ee.Geometry.Point(float(row["lon"]), float(row["lat"]))
            props = {"point_id": row["point_id"], "lon": float(row["lon"]), "lat": float(row["lat"])}
            features.append(ee.Feature(geom, props))
        return ee.FeatureCollection(features)


def _build_date_list(start_date: str, end_date: str, freq_days: int) -> list[str]:
    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)
    dates = []
    current = start
    while current <= end:
        dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=freq_days)
    return dates


def _get_modis_ndvi(date: ee.Date) -> ee.Image:
    col = ee.ImageCollection("MODIS/061/MOD13Q1").filterDate(
        date.advance(-16, "day"), date
    )
    img = col.mean().select("NDVI").multiply(0.0001)
    return img.rename("ndvi")


def _get_modis_lst(date: ee.Date) -> ee.Image:
    col = ee.ImageCollection("MODIS/061/MOD11A2").filterDate(
        date.advance(-8, "day"), date
    )
    img = col.mean().select("LST_Day_1km").multiply(0.02).subtract(273.15)
    return img.rename("lst_c")


def _get_chirps_precip(date: ee.Date) -> ee.Image:
    col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(
        date.advance(-7, "day"), date
    )
    img = col.sum().rename("precip_7d")
    return img


def _get_era5_land(date: ee.Date) -> ee.Image:
    col = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(
        date.advance(-1, "day"), date
    )
    img = col.mean().select([
        "temperature_2m",
        "evaporation",
        "surface_solar_radiation_downwards",
    ])
    img = img.rename(["t2m_k", "evap_m", "ssrd_jm2"]) \
        .addBands(img.select("t2m_k").subtract(273.15).rename("t2m_c"))
    return img


def _get_smap_soil_moisture(date: ee.Date) -> ee.Image:
    col = ee.ImageCollection("NASA_USDA/HSL/SMAP10KM_soil_moisture").filterDate(
        date.advance(-3, "day"), date
    )
    img = col.mean().select(DATA.target_band)
    return img.rename("soil_moisture")


def _get_static_layers() -> ee.Image:
    srtm = ee.Image("USGS/SRTMGL1_003")
    elevation = srtm.select("elevation").rename("elevation_m")
    slope = ee.Terrain.slope(srtm).rename("slope_deg")

    landcover = (
        ee.ImageCollection("MODIS/061/MCD12Q1")
        .sort("system:time_start", False)
        .first()
        .select("LC_Type1")
        .rename("landcover")
    )

    return elevation.addBands(slope).addBands(landcover)


def _build_feature_image(date: ee.Date) -> ee.Image:
    ndvi = _get_modis_ndvi(date)
    lst = _get_modis_lst(date)
    precip = _get_chirps_precip(date)
    era5 = _get_era5_land(date)
    smap = _get_smap_soil_moisture(date)
    static = _get_static_layers()

    return (
        ndvi.addBands(lst)
        .addBands(precip)
        .addBands(era5)
        .addBands(static)
        .addBands(smap)
        .set("date", date.format("YYYY-MM-dd"))
    )


def download_gee_timeseries(
    start_date: str = DATA.start_date,
    end_date: str = DATA.end_date,
    export_local: bool = False,
) -> Path:
    _init_ee()
    boundary = _get_morocco_boundary()
    grid_path = PATHS.data_interim / "morocco_grid.geojson"
    grid = load_or_create_grid(boundary, DATA.grid_spacing_km, grid_path)
    grid_fc = _gdf_to_ee_feature_collection(grid)

    date_list = _build_date_list(start_date, end_date, DATA.freq_days)
    out_dir = PATHS.data_raw
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = []
    for date_str in date_list:
        date = ee.Date(date_str)
        img = _build_feature_image(date)
        samples = img.sampleRegions(
            collection=grid_fc,
            scale=DATA.scale_meters,
            geometries=True,
        )
        samples = samples.map(lambda f: f.set("date", date_str))

        if export_local:
            out_path = out_dir / f"gee_samples_{date_str}.csv"
            geemap.ee_export_table(samples, out_path)
        else:
            task = ee.batch.Export.table.toDrive(
                collection=samples,
                description=f"morocco_samples_{date_str}",
                fileFormat="CSV",
            )
            task.start()
        tables.append(date_str)

    info_path = out_dir / "export_log.txt"
    info_path.write_text(
        "\n".join(tables)
        + "\nIf export_local=False, download CSVs from your GEE Drive tasks."
    )
    return info_path
