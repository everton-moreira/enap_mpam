"""
6D_inference.py
===============
Batched inference of the trained UNet++ over all buffers x years 2013-2022.

Optimizations included (per orientation memo):
  1. z-score normalization using stats saved in checkpoint (matches training)
  2. Patch 512x512 stride 256 (fewer patches vs. 256/128)
  3. TTA D4 (8 transforms: 4 rotations x 2 flips) — 3-5% F1 gain, 8x compute
  4. fp16 autocast on CUDA (~2x speedup)
  5. MapBiomas urban pre-mask (skips patches with no built-up in buffer)
  6. Global single threshold (determined once on val set, applied uniformly)
  7. Post-processing: closing(3x3) + opening(3x3) + remove_small_objects(9px)
  8. Overlap averaging preserved

Author: Vitor Pereira (orientação a Everton)
Last update: 2026-08-16

INPUTS
------
- models/unetpp_hls_national.pth  (from 6C, contains means/stds/threshold)
- HLS composites from 6A: hls_composites/{EMP_ID}_{YEAR}.tif
- coords_mcmv_cleaned.csv (EMP_ID, LAT, LON)
- Optional: MapBiomas built-up raster for pre-masking (built_up_{YEAR}.tif)

OUTPUTS
-------
- inference/{EMP_ID}_{YEAR}_mask.tif   (binary mask, optional)
- painel_favela_hls_buffer.csv         (final panel feeding DiD)

USAGE
-----
    python 6D_inference.py \\
        --checkpoint models/unetpp_hls_national.pth \\
        --hls-dir hls_composites \\
        --coords-csv data/coords_mcmv_cleaned.csv \\
        --output-dir inference \\
        --threshold 0.35 \\
        --tta \\
        --save-masks
"""

# %% Imports ------------------------------------------------------------------
import argparse
import numpy as np
import pandas as pd
import torch
import rasterio
import segmentation_models_pytorch as smp
from pathlib import Path
from tqdm import tqdm
from skimage.morphology import binary_closing, binary_opening, remove_small_objects
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="rasterio")


# %% Constants ----------------------------------------------------------------
PATCH_SIZE = 512
STRIDE = 256
BATCH_SIZE = 8
MIN_OBJECT_SIZE = 9  # pixels at 30m ~= 0.8 hectare
CLOSING_KERNEL = 3
OPENING_KERNEL = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_YEARS = list(range(2013, 2023))


# %% Model loading ------------------------------------------------------------
def load_checkpoint(ckpt_path: str) -> dict:
    ck = torch.load(ckpt_path, map_location=DEVICE)
    model = smp.UnetPlusPlus(
        encoder_name=ck["encoder_name"],
        encoder_weights=None,
        in_channels=ck["in_channels"],
        classes=1,
        activation=None,
    ).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"[MODEL] Loaded {ck['encoder_name']} trained {ck.get('trained_on','?')}, "
          f"best_f1_pos={ck.get('best_f1_pos','?'):.3f}")
    return {
        "model": model,
        "means": np.array(ck["means"], dtype=np.float32).reshape(-1, 1, 1),
        "stds": np.array(ck["stds"], dtype=np.float32).reshape(-1, 1, 1),
        "band_names": ck.get("band_names"),
    }


# %% TTA ----------------------------------------------------------------------
D4_TRANSFORMS = [
    ("identity", lambda x: x, lambda y: y),
    ("rot90",    lambda x: torch.rot90(x, 1, (-2, -1)),  lambda y: torch.rot90(y, -1, (-2, -1))),
    ("rot180",   lambda x: torch.rot90(x, 2, (-2, -1)),  lambda y: torch.rot90(y, -2, (-2, -1))),
    ("rot270",   lambda x: torch.rot90(x, 3, (-2, -1)),  lambda y: torch.rot90(y, -3, (-2, -1))),
    ("flipH",    lambda x: torch.flip(x, [-1]),          lambda y: torch.flip(y, [-1])),
    ("flipV",    lambda x: torch.flip(x, [-2]),          lambda y: torch.flip(y, [-2])),
    ("flipH_rot90", lambda x: torch.rot90(torch.flip(x, [-1]), 1, (-2, -1)),
                     lambda y: torch.flip(torch.rot90(y, -1, (-2, -1)), [-1])),
    ("flipV_rot90", lambda x: torch.rot90(torch.flip(x, [-2]), 1, (-2, -1)),
                     lambda y: torch.flip(torch.rot90(y, -1, (-2, -1)), [-2])),
]


@torch.no_grad()
def predict_batch_tta(model, x_batch: torch.Tensor, use_tta: bool) -> torch.Tensor:
    """Predict a batch of patches with optional D4 TTA. Returns probs (B, H, W)."""
    if not use_tta:
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda"), dtype=torch.float16):
            logits = model(x_batch)
        return torch.sigmoid(logits.float()).squeeze(1)

    accum = torch.zeros((x_batch.shape[0], x_batch.shape[-2], x_batch.shape[-1]),
                        device=DEVICE, dtype=torch.float32)
    for name, fwd, inv in D4_TRANSFORMS:
        xt = fwd(x_batch)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda"), dtype=torch.float16):
            logits = model(xt)
        probs = torch.sigmoid(logits.float()).squeeze(1)
        accum = accum + inv(probs)
    return accum / len(D4_TRANSFORMS)


# %% Pre-mask via MapBiomas ---------------------------------------------------
def load_urban_mask(mapbiomas_tif: str | None, hls_tif: str, urban_class: int = 24,
                    dilate_m: float = 500.0) -> np.ndarray | None:
    """Load MapBiomas built-up mask, reproject to HLS grid, dilate. Returns
    boolean array (H, W) or None if no MapBiomas file given.
    """
    if not mapbiomas_tif or not Path(mapbiomas_tif).exists():
        return None

    from rasterio.warp import reproject, Resampling
    from scipy.ndimage import binary_dilation

    with rasterio.open(hls_tif) as ref:
        ref_shape = (ref.height, ref.width)
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_bounds = ref.bounds

    with rasterio.open(mapbiomas_tif) as src:
        # Read only window covering HLS extent (for speed)
        window = src.window(*ref_bounds)
        src_data = src.read(1, window=window)
        src_transform = src.window_transform(window)

    urban_native = (src_data == urban_class).astype(np.uint8)
    out = np.zeros(ref_shape, dtype=np.uint8)
    reproject(
        source=urban_native, destination=out,
        src_transform=src_transform, src_crs=src.crs,
        dst_transform=ref_transform, dst_crs=ref_crs,
        resampling=Resampling.nearest,
    )

    # Dilate by dilate_m meters (converted to pixels using ref transform)
    pixel_size_m = abs(ref_transform.a)  # assume square pixels ~30m
    n_iter = int(dilate_m / pixel_size_m)
    dilated = binary_dilation(out.astype(bool), iterations=n_iter)
    return dilated


# %% Post-processing ----------------------------------------------------------
def post_process(mask: np.ndarray, min_size: int = MIN_OBJECT_SIZE) -> np.ndarray:
    """Binary closing + opening + remove small objects."""
    m = binary_closing(mask, footprint=np.ones((CLOSING_KERNEL, CLOSING_KERNEL)))
    m = binary_opening(m, footprint=np.ones((OPENING_KERNEL, OPENING_KERNEL)))
    m = remove_small_objects(m, min_size=min_size)
    return m


# %% Inference on one image ---------------------------------------------------
@torch.no_grad()
def infer_one_image(
    model, means: np.ndarray, stds: np.ndarray,
    hls_tif: str,
    urban_mask: np.ndarray | None,
    threshold: float,
    use_tta: bool = True,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Slide window inference. Returns (prob_map, count_map)."""
    with rasterio.open(hls_tif) as src:
        arr = src.read().astype(np.float32)  # (C, H, W)

    C, H, W = arr.shape
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = (arr - means) / np.where(stds < 1e-8, 1.0, stds)

    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.uint16)

    # Coordinates + urban pre-mask filter
    coords = []
    for y0 in range(0, max(1, H - patch_size + 1), stride):
        for x0 in range(0, max(1, W - patch_size + 1), stride):
            y1, x1 = y0 + patch_size, x0 + patch_size
            if y1 > H or x1 > W:
                continue
            if urban_mask is not None:
                if not urban_mask[y0:y1, x0:x1].any():
                    continue  # skip patches with no urban footprint nearby
            coords.append((y0, x0))

    if not coords:
        return prob_map, count_map

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i:i + batch_size]
        batch = np.stack([
            arr[:, y0:y0 + patch_size, x0:x0 + patch_size]
            for y0, x0 in batch_coords
        ], axis=0)
        x_batch = torch.from_numpy(batch).float().to(DEVICE, non_blocking=True)

        probs = predict_batch_tta(model, x_batch, use_tta)  # (B, H, W)
        probs_np = probs.cpu().numpy()

        for k, (y0, x0) in enumerate(batch_coords):
            prob_map[y0:y0 + patch_size, x0:x0 + patch_size] += probs_np[k]
            count_map[y0:y0 + patch_size, x0:x0 + patch_size] += 1

    valid = count_map > 0
    prob_map[valid] /= count_map[valid]
    return prob_map, count_map


def prob_map_to_stats(prob_map: np.ndarray, threshold: float,
                      hls_tif: str) -> dict:
    """Convert prob map to binary + compute area statistics."""
    binary = prob_map >= threshold
    binary = post_process(binary)

    with rasterio.open(hls_tif) as src:
        transform = src.transform
    pixel_area_m2 = abs(transform.a * transform.e)
    pixel_area_km2 = pixel_area_m2 / 1e6

    n_pos = int(binary.sum())
    area_favela_km2 = n_pos * pixel_area_km2
    area_total_km2 = binary.size * pixel_area_km2
    perc = 100.0 * area_favela_km2 / area_total_km2 if area_total_km2 > 0 else 0.0

    return {
        "N_PIXELS_FAVELA": n_pos,
        "AREA_FAVELA_HLS_KM2": area_favela_km2,
        "AREA_BUFFER_KM2": area_total_km2,
        "PERC_AREA_FAVELA_HLS": perc,
    }, binary


# %% Main ---------------------------------------------------------------------
def main(
    checkpoint: str,
    hls_dir: str,
    coords_csv: str,
    output_dir: str,
    threshold: float = 0.35,
    tta: bool = True,
    save_masks: bool = False,
    years: list[int] = DEFAULT_YEARS,
    mapbiomas_dir: str | None = None,
    emp_ids: list[int] | None = None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hls_dir = Path(hls_dir)

    ck = load_checkpoint(checkpoint)
    model = ck["model"]
    means = ck["means"]
    stds = ck["stds"]

    coords = pd.read_csv(coords_csv)
    if emp_ids:
        coords = coords[coords["EMP_ID"].isin(emp_ids)]

    print(f"[INFO] Device: {DEVICE}  TTA: {tta}  Threshold: {threshold}")
    print(f"[INFO] Processing {len(coords)} buffers x {len(years)} years = "
          f"{len(coords)*len(years)} inferences.")

    rows = []
    for _, row in tqdm(coords.iterrows(), total=len(coords), desc="Buffers"):
        emp_id = int(row["EMP_ID"])
        for year in years:
            hls_tif = hls_dir / f"{emp_id}_{year}.tif"
            if not hls_tif.exists():
                rows.append({"EMP_ID": emp_id, "YEAR": year, "STATUS": "no_hls_file"})
                continue

            mapbiomas_tif = None
            if mapbiomas_dir:
                mapbiomas_tif = Path(mapbiomas_dir) / f"brazil_coverage_{year}.tif"
                if not mapbiomas_tif.exists():
                    mapbiomas_tif = None

            urban_mask = load_urban_mask(str(mapbiomas_tif) if mapbiomas_tif else None,
                                         str(hls_tif))

            prob_map, count_map = infer_one_image(
                model, means, stds, str(hls_tif), urban_mask,
                threshold=threshold, use_tta=tta,
            )

            stats, binary = prob_map_to_stats(prob_map, threshold, str(hls_tif))

            row_out = {
                "EMP_ID": emp_id, "YEAR": year,
                "LAT": row.get("LAT"), "LON": row.get("LON"),
                "COD_IBGE": row.get("COD_IBGE"),
                "N_TILES_PROCESSED": int((count_map > 0).sum()) // (PATCH_SIZE * PATCH_SIZE),
                "THRESHOLD_USED": threshold,
                "TTA": tta,
                "STATUS": "ok",
                **stats,
            }
            rows.append(row_out)

            if save_masks:
                mask_path = output_dir / f"{emp_id}_{year}_mask.tif"
                with rasterio.open(hls_tif) as src:
                    meta = src.meta.copy()
                meta.update(count=1, dtype="uint8", nodata=0)
                with rasterio.open(mask_path, "w", **meta) as dst:
                    dst.write(binary.astype(np.uint8), 1)

    panel = pd.DataFrame(rows)
    panel_path = output_dir / "painel_favela_hls_buffer.csv"
    panel.to_csv(panel_path, index=False)
    print(f"[DONE] Painel: {panel_path}  n_rows={len(panel)}")


# %% CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hls-dir", required=True)
    parser.add_argument("--coords-csv", required=True)
    parser.add_argument("--output-dir", default="inference")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--tta", action="store_true", help="Enable D4 TTA")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    parser.add_argument("--mapbiomas-dir", default=None,
                        help="Folder with brazil_coverage_{YEAR}.tif files")
    parser.add_argument("--emp-ids", type=int, nargs="+", default=None)
    args = parser.parse_args()

    main(args.checkpoint, args.hls_dir, args.coords_csv, args.output_dir,
         args.threshold, args.tta, args.save_masks, args.years,
         args.mapbiomas_dir, args.emp_ids)
