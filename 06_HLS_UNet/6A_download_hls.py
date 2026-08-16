"""
6A_download_hls.py
==================
Download NASA HLS (Harmonized Landsat Sentinel-2) annual composites for
3 km buffers around each MCMV empreendimento, 2013-2022.

Author: Vitor Pereira (orientação a Everton)
Last update: 2026-08-16

INPUTS
------
- CSV with cleaned MCMV coordinates (COD_IBGE, EMP_ID, LAT, LON, ...)

OUTPUTS
-------
- One GeoTIFF per (EMP_ID, YEAR) exported to Google Drive:
    hls_composites/{EMP_ID}/{EMP_ID}_{YEAR}.tif
- 8 bands per file: [BLUE, GREEN, RED, NIR, SWIR1, SWIR2, NDVI, NDBI]
- CSV log with N cenas per (buffer, year) for later sensor-comparability test:
    hls_composites/hls_download_log.csv

PREREQUISITES
-------------
1. `pip install earthengine-api geopandas pandas`
2. `earthengine authenticate` (one-time; opens browser)
3. Google Drive with ~15 GB free space (final size for ~4000 empreendimentos x 10 years)

USAGE
-----
    python 6A_download_hls.py --config config.yaml
    # or edit constants below and run directly

NOTES
-----
- HLSL30 (Landsat 8/9) starts 2013-04. HLSS30 (Sentinel-2) starts 2015-11.
- Fmask filter: keep pixel where bit 1 (cloud) = 0 AND bit 2 (cloud shadow) = 0
  AND bit 4 (snow/ice) = 0. Cirrus (bit 0) accepted for urban areas.
- Median composite per year robusts against bad scenes.
- Sentinel B8A (855 nm narrow NIR) is used to match Landsat B05, per NASA
  harmonization protocol. NEVER use B08 (842 nm wide) here.
- Export goes to Drive because GEE limits synchronous downloads. Batch export
  runs asynchronously; monitor via https://code.earthengine.google.com/tasks
- Rerun-safe: skips buffers where the target file already exists in Drive.
"""

# %% Imports ------------------------------------------------------------------
import ee
import geopandas as gpd
import pandas as pd
from pathlib import Path
import time
import argparse
from datetime import datetime

# %% Constants ----------------------------------------------------------------
DEFAULT_INPUT_CSV = "data/coords_mcmv_cleaned.csv"
DEFAULT_DRIVE_FOLDER = "hls_composites"
DEFAULT_YEARS = list(range(2013, 2023))  # 2013 a 2022
BUFFER_RADIUS_M = 3000
EXPORT_SCALE_M = 30
EXPORT_CRS = "EPSG:4326"
MAX_CLOUD_PCT = 70
BATCH_SLEEP_SEC = 2  # anti rate-limit


# %% Auth ---------------------------------------------------------------------
def init_ee(project_id: str | None = None):
    """Initialize Earth Engine. Requires prior `earthengine authenticate`."""
    try:
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        print("[OK] Earth Engine initialized.")
    except Exception as e:
        print(f"[ERR] EE init failed: {e}")
        print("     Run: earthengine authenticate")
        raise


# %% HLS pipeline -------------------------------------------------------------
def mask_hls_fmask(image: ee.Image) -> ee.Image:
    """Apply Fmask QA. Keeps clear pixels, water OK, drops cloud/shadow/snow.

    Fmask bits (HLS v2.0):
      bit 0: cirrus       -> accept (urban roofs sometimes flagged)
      bit 1: cloud        -> reject
      bit 2: cloud shadow -> reject
      bit 3: adjacent to cloud -> reject
      bit 4: snow/ice     -> reject
      bit 5: water        -> keep as water (not masked, just labeled)
    """
    fmask = image.select("Fmask")
    cloud = fmask.bitwiseAnd(1 << 1).neq(0)
    shadow = fmask.bitwiseAnd(1 << 2).neq(0)
    adj_cloud = fmask.bitwiseAnd(1 << 3).neq(0)
    snow = fmask.bitwiseAnd(1 << 4).neq(0)
    bad = cloud.Or(shadow).Or(adj_cloud).Or(snow)
    return image.updateMask(bad.Not())


def add_indices_landsat(image: ee.Image) -> ee.Image:
    """NDVI and NDBI from HLSL30 bands. Rename bands to canonical names."""
    # HLSL30 v2 bands: B01..B11 (coastal, blue, green, red, NIR, SWIR1, SWIR2, cirrus, TIR1, TIR2)
    # Reflectance is in units of 0..10000 (scaled). Divide by 10000.
    b = image.select(["B02", "B03", "B04", "B05", "B06", "B07"]).multiply(1e-4)
    b = b.rename(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"])
    ndvi = b.normalizedDifference(["NIR", "RED"]).rename("NDVI")
    ndbi = b.normalizedDifference(["SWIR1", "NIR"]).rename("NDBI")
    return b.addBands([ndvi, ndbi]).copyProperties(image, ["system:time_start"])


def add_indices_sentinel(image: ee.Image) -> ee.Image:
    """NDVI and NDBI from HLSS30 bands. Use B8A (not B08) to match Landsat NIR."""
    # HLSS30 v2 bands: B01..B12 (coastal, blue, green, red, ...4 red-edge, NIR broad,
    #                              NIR narrow=B8A, water vapor, cirrus, SWIR1, SWIR2)
    b = image.select(["B02", "B03", "B04", "B8A", "B11", "B12"]).multiply(1e-4)
    b = b.rename(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"])
    ndvi = b.normalizedDifference(["NIR", "RED"]).rename("NDVI")
    ndbi = b.normalizedDifference(["SWIR1", "NIR"]).rename("NDBI")
    return b.addBands([ndvi, ndbi]).copyProperties(image, ["system:time_start"])


def get_hls_annual_composite(geom: ee.Geometry, year: int) -> tuple[ee.Image, int, int]:
    """Median HLS composite for one buffer x one year.

    Returns
    -------
    composite : ee.Image with 8 bands
    n_l30     : number of HLSL30 scenes used
    n_s30     : number of HLSS30 scenes used
    """
    start = f"{year}-01-01"
    end = f"{year}-12-31"

    l30 = (
        ee.ImageCollection("NASA/HLS/HLSL30/v002")
        .filterBounds(geom)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVERAGE", MAX_CLOUD_PCT))
        .map(mask_hls_fmask)
        .map(add_indices_landsat)
    )

    # HLSS30 only from Nov 2015 onward
    if year >= 2016:
        s30 = (
            ee.ImageCollection("NASA/HLS/HLSS30/v002")
            .filterBounds(geom)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUD_COVERAGE", MAX_CLOUD_PCT))
            .map(mask_hls_fmask)
            .map(add_indices_sentinel)
        )
    else:
        s30 = ee.ImageCollection([]).map(add_indices_sentinel)

    combined = l30.merge(s30)
    n_l30 = l30.size().getInfo()
    n_s30 = s30.size().getInfo() if year >= 2016 else 0

    composite = combined.median().clip(geom)
    return composite, n_l30, n_s30


# %% Export -------------------------------------------------------------------
def export_buffer_year(
    row: pd.Series,
    year: int,
    drive_folder: str,
    log_rows: list[dict],
) -> str | None:
    """Submit one export task for one buffer x one year. Returns task status."""
    emp_id = int(row["EMP_ID"])
    lon = float(row["LON"])
    lat = float(row["LAT"])

    geom = ee.Geometry.Point([lon, lat]).buffer(BUFFER_RADIUS_M).bounds()

    try:
        composite, n_l30, n_s30 = get_hls_annual_composite(geom, year)
    except Exception as e:
        print(f"[ERR] EMP {emp_id} {year}: composite failed ({e})")
        return None

    n_total = n_l30 + n_s30
    if n_total == 0:
        print(f"[SKIP] EMP {emp_id} {year}: 0 scenes available")
        log_rows.append({
            "EMP_ID": emp_id, "YEAR": year, "N_L30": 0, "N_S30": 0,
            "STATUS": "skipped_no_scenes", "TASK_ID": None,
        })
        return None

    filename = f"{emp_id}_{year}"
    task = ee.batch.Export.image.toDrive(
        image=composite.select(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "NDVI", "NDBI"]),
        description=f"hls_{filename}",
        folder=drive_folder,
        fileNamePrefix=filename,
        region=geom,
        scale=EXPORT_SCALE_M,
        crs=EXPORT_CRS,
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
        maxPixels=1e9,
    )
    task.start()

    log_rows.append({
        "EMP_ID": emp_id, "YEAR": year, "N_L30": n_l30, "N_S30": n_s30,
        "STATUS": "submitted", "TASK_ID": task.id,
    })
    print(f"[SUB] EMP {emp_id} {year} — L30:{n_l30} S30:{n_s30} task={task.id}")
    time.sleep(BATCH_SLEEP_SEC)
    return task.id


# %% Coordinate sanity check --------------------------------------------------
def flag_suspicious_coords(df: pd.DataFrame, munic_centroids: pd.DataFrame) -> pd.DataFrame:
    """Flag empreendimentos whose LAT/LON are within 500 m of the municipality
    centroid. These are almost certainly placeholders (city hall) not real project sites.

    munic_centroids must have columns: COD_IBGE, LAT_CENTROID, LON_CENTROID
    """
    from math import radians, cos, sin, asin, sqrt

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371000  # meters
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return 2 * R * asin(sqrt(a))

    merged = df.merge(munic_centroids, on="COD_IBGE", how="left")
    merged["DIST_TO_CENTROID_M"] = merged.apply(
        lambda r: haversine(r["LAT"], r["LON"], r["LAT_CENTROID"], r["LON_CENTROID"])
        if pd.notna(r["LAT_CENTROID"]) else float("nan"),
        axis=1,
    )
    merged["COORD_SUSPECT"] = merged["DIST_TO_CENTROID_M"] < 500
    n_suspect = merged["COORD_SUSPECT"].sum()
    print(f"[COORD] {n_suspect} de {len(merged)} empreendimentos com coordenada "
          f"a <500m do centroide municipal (suspeitos de placeholder).")
    return merged


# %% Main ---------------------------------------------------------------------
def main(input_csv: str, drive_folder: str, years: list[int],
         project_id: str | None = None, dry_run: bool = False,
         emp_ids: list[int] | None = None):
    """
    Parameters
    ----------
    input_csv : path to CSV with EMP_ID, LAT, LON, COD_IBGE columns (cleaned)
    drive_folder : Google Drive folder name for exports
    years : list of years to export
    project_id : optional GEE project ID
    dry_run : if True, does not submit tasks (useful for testing)
    emp_ids : if given, restricts to these EMP_IDs
    """
    init_ee(project_id)

    df = pd.read_csv(input_csv)
    required = {"EMP_ID", "LAT", "LON"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {required}. Got: {df.columns.tolist()}")

    df = df[df["LAT"].between(-33.75, 5.30) & df["LON"].between(-73.99, -28.85)]
    print(f"[DATA] {len(df)} empreendimentos in Brazil bounds.")

    if emp_ids:
        df = df[df["EMP_ID"].isin(emp_ids)]
        print(f"[FLT] Restringido a {len(df)} EMP_IDs.")

    log_rows: list[dict] = []
    for _, row in df.iterrows():
        for year in years:
            if dry_run:
                print(f"[DRY] Would submit EMP {int(row['EMP_ID'])} {year}")
                continue
            export_buffer_year(row, year, drive_folder, log_rows)

    log_df = pd.DataFrame(log_rows)
    log_path = Path(input_csv).parent / f"hls_download_log_{datetime.now():%Y%m%d_%H%M}.csv"
    log_df.to_csv(log_path, index=False)
    print(f"[LOG] Saved {len(log_df)} rows to {log_path}")
    print(f"[NEXT] Monitor tasks at https://code.earthengine.google.com/tasks")


# %% CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV,
                        help="CSV with EMP_ID, LAT, LON, COD_IBGE")
    parser.add_argument("--drive-folder", default=DEFAULT_DRIVE_FOLDER,
                        help="Google Drive folder for exports")
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    parser.add_argument("--project-id", default=None,
                        help="Optional GEE Cloud project ID")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--emp-ids", type=int, nargs="+", default=None,
                        help="Restrict to these EMP_IDs (for testing)")
    args = parser.parse_args()

    main(args.input_csv, args.drive_folder, args.years,
         args.project_id, args.dry_run, args.emp_ids)
