"""
6B_generate_patches.py
======================
Rasterize IBGE labels (AGSN 2019 preliminary + FCU 2022) aligned to HLS grid,
extract 256x256 patches with stride 128, compute per-band normalization
statistics, and split train/val by buffer (not by patch — prevents leakage).

Author: Vitor Pereira (orientação a Everton)
Last update: 2026-08-16

INPUTS
------
- HLS composites (from 6A): hls_composites/{EMP_ID}_{YEAR}.tif
- IBGE FCU 2022 shapefile: IBGE_FCU_2022/qg_2022_670_fcu_agreg.shp
- IBGE AGSN 2019 (preliminar) shapefile: agsn_2019/AGSN_2019.shp
- Empreendimentos CSV (cleaned, matches 6A input)

OUTPUTS
-------
- patches/train/*.npz     (x, y arrays)
- patches/val/*.npz       (x, y arrays)
- patches/stats_train.json  (per-band means/stds + pos_weight)
- patches/split_manifest.csv (EMP_ID -> split assignment)

DESIGN CHOICES
--------------
- LABELS: AGSN 2019 for training in 2019 imagery; FCU 2022 for training in
  2022 imagery. NEVER cross-mixed (would create false temporal drift).
- SPLIT: 80/20 by EMP_ID, stratified by region and by presence of favela.
  Splitting by patch leaks — patches from the same buffer share context.
- PATCH SIZE: 256x256 (7.68 km x 7.68 km at 30 m). Stride 128 (50% overlap).
- FILTER: keep patch if it has >=20 positive pixels OR is in the top 3
  patches of a buffer with no positives (fallback ensures no buffer is
  excluded entirely, but we heavily bias toward positive patches).
- NORMALIZATION: z-score per band, computed on train patches only. Saved
  in stats_train.json for reuse in 6C training and 6D inference (fixing the
  distribution shift bug from the original pipeline).
"""

# %% Imports ------------------------------------------------------------------
import argparse
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="rasterio")

# %% Constants ----------------------------------------------------------------
PATCH_SIZE = 256
STRIDE = 128
N_BANDS = 8  # BLUE GREEN RED NIR SWIR1 SWIR2 NDVI NDBI
MIN_POS_PIXELS = 20  # patch keep threshold
TOPK_FALLBACK = 3    # top K patches by positive coverage if none passes
VAL_FRAC = 0.20
SEED = 42
TRAINING_YEARS = [2019, 2022]

LABEL_YEAR_MAP = {
    2019: "AGSN_2019",
    2022: "FCU_2022",
}


# %% Label rasterization ------------------------------------------------------
def rasterize_labels_to_raster_grid(
    labels_gdf: gpd.GeoDataFrame,
    raster_path: str,
) -> np.ndarray:
    """Burn favela polygons into a binary raster aligned to raster_path grid.

    Returns array of shape (H, W) uint8 with 1 inside any polygon, 0 outside.
    """
    with rasterio.open(raster_path) as src:
        transform = src.transform
        out_shape = (src.height, src.width)
        raster_crs = src.crs

    if labels_gdf.crs != raster_crs:
        labels_gdf = labels_gdf.to_crs(raster_crs)

    shapes = [(geom, 1) for geom in labels_gdf.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        return np.zeros(out_shape, dtype=np.uint8)

    mask = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        default_value=1,
        dtype=np.uint8,
    )
    return mask


def load_labels(fcu_2022_path: str, agsn_2019_path: str) -> dict[int, gpd.GeoDataFrame]:
    """Load both IBGE label sources. Returns {year: gdf}."""
    labels = {}
    if Path(fcu_2022_path).exists():
        gdf = gpd.read_file(fcu_2022_path)
        gdf["geometry"] = gdf.buffer(0)  # fix invalid geoms
        labels[2022] = gdf
        print(f"[LBL] FCU 2022: {len(gdf)} polygons")
    else:
        print(f"[WARN] FCU 2022 not found at {fcu_2022_path}")

    if Path(agsn_2019_path).exists():
        gdf = gpd.read_file(agsn_2019_path)
        gdf["geometry"] = gdf.buffer(0)
        labels[2019] = gdf
        print(f"[LBL] AGSN 2019: {len(gdf)} polygons")
    else:
        print(f"[WARN] AGSN 2019 not found at {agsn_2019_path}")

    return labels


# %% Patch extraction ---------------------------------------------------------
def extract_patches_from_raster(
    x_arr: np.ndarray,   # (C, H, W)
    y_arr: np.ndarray,   # (H, W)
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    min_pos: int = MIN_POS_PIXELS,
    topk_fallback: int = TOPK_FALLBACK,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Slide window over raster, return patches meeting positive-pixel threshold.

    If no patch meets threshold, returns top-K patches by positive count as fallback
    (ensures buffers without dense favela still contribute negative examples).
    """
    _, H, W = x_arr.shape
    all_candidates: list[tuple[int, np.ndarray, np.ndarray]] = []

    for y0 in range(0, H - patch_size + 1, stride):
        for x0 in range(0, W - patch_size + 1, stride):
            px = x_arr[:, y0:y0 + patch_size, x0:x0 + patch_size]
            py = y_arr[y0:y0 + patch_size, x0:x0 + patch_size]

            if np.any(np.isnan(px).all(axis=0)):
                continue  # skip if any pixel has all bands NaN

            pos = int(py.sum())
            all_candidates.append((pos, px.copy(), py.copy()))

    if not all_candidates:
        return []

    passing = [(px, py) for pos, px, py in all_candidates if pos >= min_pos]
    if passing:
        return passing

    # Fallback: top K by positive coverage
    all_candidates.sort(key=lambda t: -t[0])
    return [(px, py) for _, px, py in all_candidates[:topk_fallback]]


def process_one_buffer_year(
    emp_id: int,
    year: int,
    tif_path: str,
    labels_gdf: gpd.GeoDataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load one HLS composite, rasterize labels, extract patches."""
    if not Path(tif_path).exists():
        return []

    with rasterio.open(tif_path) as src:
        x_arr = src.read().astype(np.float32)  # (C, H, W)

    if x_arr.shape[0] < N_BANDS:
        return []

    y_arr = rasterize_labels_to_raster_grid(labels_gdf, tif_path)
    patches = extract_patches_from_raster(x_arr[:N_BANDS], y_arr)
    return patches


# %% Split by buffer ----------------------------------------------------------
def split_train_val_by_buffer(
    emp_ids: list[int],
    val_frac: float = VAL_FRAC,
    seed: int = SEED,
    stratify_col: pd.Series | None = None,
) -> dict[int, str]:
    """Return {EMP_ID: 'train' | 'val'}. Split by buffer, not by patch."""
    rng = np.random.default_rng(seed)
    n = len(emp_ids)

    if stratify_col is None:
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = int(n * val_frac)
        val_set = set(int(emp_ids[i]) for i in idx[:n_val])
        return {int(e): ("val" if e in val_set else "train") for e in emp_ids}

    # Stratified
    assignments = {}
    for stratum, group in pd.DataFrame({"emp": emp_ids, "stratum": stratify_col}).groupby("stratum"):
        emps = group["emp"].tolist()
        rng.shuffle(emps)
        n_val = max(1, int(len(emps) * val_frac))
        for i, e in enumerate(emps):
            assignments[int(e)] = "val" if i < n_val else "train"
    return assignments


# %% Compute normalization stats ----------------------------------------------
def compute_stats(patches: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Per-band mean, std, and empirical pos_weight from train patches."""
    if not patches:
        raise ValueError("No patches to compute stats from.")

    # Stack all x -> (N, C, H, W)
    xs = np.stack([p[0] for p in patches], axis=0)
    ys = np.stack([p[1] for p in patches], axis=0)

    # Replace NaN/inf with 0 before stats (they'll be masked in training)
    xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Compute per-band mean and std across all pixels
    C = xs.shape[1]
    means = xs.reshape(-1, C, xs.shape[2] * xs.shape[3]).mean(axis=(0, 2)).astype(float).tolist()
    stds = xs.reshape(-1, C, xs.shape[2] * xs.shape[3]).std(axis=(0, 2)).astype(float).tolist()

    # Pos weight for BCE: (1 - prev) / prev
    prev = float(ys.mean())
    prev = max(prev, 1e-6)
    pos_weight = float((1.0 - prev) / prev)

    return {
        "means": means,
        "stds": stds,
        "prevalence": prev,
        "pos_weight": pos_weight,
        "n_patches": len(patches),
        "band_names": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "NDVI", "NDBI"],
    }


# %% Main ---------------------------------------------------------------------
def main(
    hls_dir: str,
    fcu_2022_path: str,
    agsn_2019_path: str,
    coords_csv: str,
    output_dir: str,
):
    hls_dir = Path(hls_dir)
    output_dir = Path(output_dir)
    (output_dir / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "val").mkdir(parents=True, exist_ok=True)

    coords = pd.read_csv(coords_csv)
    if "REGIAO" not in coords.columns:
        coords["REGIAO"] = "todos"  # dummy if not present

    labels = load_labels(fcu_2022_path, agsn_2019_path)

    if not labels:
        raise RuntimeError("No IBGE labels loaded. Cannot proceed.")

    # Split by buffer (before generating patches, so val patches are never seen in train)
    stratify = coords["REGIAO"].astype(str)
    split_assign = split_train_val_by_buffer(coords["EMP_ID"].tolist(),
                                             stratify_col=stratify)
    print(f"[SPLIT] {sum(1 for v in split_assign.values() if v=='train')} train / "
          f"{sum(1 for v in split_assign.values() if v=='val')} val (by buffer)")

    manifest_rows = []
    train_patches: list[tuple[np.ndarray, np.ndarray]] = []
    val_patches: list[tuple[np.ndarray, np.ndarray]] = []

    for _, row in tqdm(coords.iterrows(), total=len(coords), desc="Buffers"):
        emp_id = int(row["EMP_ID"])
        split = split_assign.get(emp_id, "train")

        for year in TRAINING_YEARS:
            if year not in labels:
                continue
            tif_path = hls_dir / f"{emp_id}_{year}.tif"
            patches = process_one_buffer_year(emp_id, year, str(tif_path), labels[year])
            if not patches:
                continue

            for i, (px, py) in enumerate(patches):
                fname = f"{emp_id}_{year}_p{i:03d}.npz"
                out_path = output_dir / split / fname
                np.savez_compressed(out_path, x=px.astype(np.float32),
                                   y=py.astype(np.uint8))
                manifest_rows.append({
                    "EMP_ID": emp_id, "YEAR": year, "PATCH_IDX": i,
                    "SPLIT": split, "N_POSITIVE": int(py.sum()),
                    "LABEL_SOURCE": LABEL_YEAR_MAP[year],
                    "FILE": str(out_path.relative_to(output_dir)),
                })
                if split == "train":
                    train_patches.append((px, py))
                else:
                    val_patches.append((px, py))

    # Save manifest
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(output_dir / "split_manifest.csv", index=False)
    print(f"[MFT] {len(manifest_df)} patches total. "
          f"Train: {(manifest_df['SPLIT']=='train').sum()} | "
          f"Val: {(manifest_df['SPLIT']=='val').sum()}")

    # Compute stats on train patches
    stats = compute_stats(train_patches)
    with open(output_dir / "stats_train.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[STAT] Prevalence: {stats['prevalence']:.4%}  pos_weight: {stats['pos_weight']:.1f}")
    print(f"[STAT] Means: {[f'{m:.4f}' for m in stats['means']]}")
    print(f"[STAT] Stds:  {[f'{s:.4f}' for s in stats['stds']]}")
    print(f"[STAT] Saved to {output_dir / 'stats_train.json'}")


# %% CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hls-dir", required=True, help="Folder with HLS GeoTIFFs from 6A")
    parser.add_argument("--fcu-2022", required=True, help="Path to IBGE FCU 2022 shapefile")
    parser.add_argument("--agsn-2019", required=True, help="Path to AGSN 2019 shapefile")
    parser.add_argument("--coords-csv", required=True, help="CSV with EMP_ID, LAT, LON, REGIAO")
    parser.add_argument("--output-dir", default="patches", help="Output folder for patches")
    args = parser.parse_args()

    main(args.hls_dir, args.fcu_2022, args.agsn_2019, args.coords_csv, args.output_dir)
