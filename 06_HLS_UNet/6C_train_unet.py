"""
6C_train_unet.py
================
Train UNet++ with EfficientNet-B3 encoder on HLS buffer patches. Fixes multiple
bugs from the original pipeline:

  1. Normalization applied at training time using train-set stats (saved to
     checkpoint for reuse at inference). Eliminates distribution shift.
  2. ComboLoss = 0.5*Dice + 0.5*BCE(pos_weight) — handles ~1% class imbalance
     properly instead of raw BCE.
  3. Albumentations data augmentation (D4 + brightness/contrast + dropout).
  4. F1 tracked on POSITIVE PATCHES ONLY (fixes the inflated F1 reporting).
  5. Single national model (not per UF/YEAR).
  6. Best checkpoint by val F1 on positives, not val loss.

Author: Vitor Pereira (orientação a Everton)
Last update: 2026-08-16

INPUTS
------
- patches/train/*.npz     (from 6B)
- patches/val/*.npz       (from 6B)
- patches/stats_train.json (from 6B)

OUTPUTS
-------
- models/unetpp_hls_national.pth  (best checkpoint by val F1)
- models/train_log.csv            (per-epoch metrics)

USAGE
-----
    python 6C_train_unet.py --patches-dir patches --output-dir models
"""

# %% Imports ------------------------------------------------------------------
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# %% Constants ----------------------------------------------------------------
IN_CHANNELS = 8
ENCODER_NAME = "efficientnet-b3"
PATCH_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 8
LR_SCHEDULER_PATIENCE = 3
DICE_WEIGHT = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42


# %% Dataset ------------------------------------------------------------------
class HLSPatchDataset(Dataset):
    """Loads .npz patches, normalizes with train-set stats, applies augs (train only)."""

    def __init__(self, patch_dir: Path, means: np.ndarray, stds: np.ndarray,
                 augment: bool = False):
        self.files = sorted(Path(patch_dir).glob("*.npz"))
        self.means = means.astype(np.float32).reshape(-1, 1, 1)   # (C,1,1)
        self.stds = np.where(stds < 1e-8, 1.0, stds).astype(np.float32).reshape(-1, 1, 1)
        self.augment = augment

        if augment:
            # Albumentations expects HxWxC. Applied per-band with same spatial transform.
            self.aug = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.4),
                A.CoarseDropout(max_holes=4, max_height=32, max_width=32,
                                min_holes=1, min_height=8, min_width=8, p=0.3),
            ], additional_targets={})

        if not self.files:
            raise RuntimeError(f"No .npz patches in {patch_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        x = data["x"].astype(np.float32)  # (C, H, W)
        y = data["y"].astype(np.float32)  # (H, W)

        # Handle NaN/Inf BEFORE normalization
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # z-score normalization using train stats
        x = (x - self.means) / self.stds

        # Augmentation (spatial + brightness/contrast). Only affects spatial dims.
        if self.augment:
            # Albumentations needs HWC for image and HW for mask
            x_hwc = np.transpose(x, (1, 2, 0))
            out = self.aug(image=x_hwc, mask=y)
            x = np.transpose(out["image"], (2, 0, 1))
            y = out["mask"]

        return torch.from_numpy(x).float(), torch.from_numpy(y).float().unsqueeze(0)


# %% Losses -------------------------------------------------------------------
class ComboLoss(nn.Module):
    """0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss(pos_weight).

    Handles ~1% class imbalance properly. Weights configurable.
    """

    def __init__(self, pos_weight: float, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.dice_w = dice_weight

    def to(self, device):
        super().to(device)
        self.bce.pos_weight = self.bce.pos_weight.to(device)
        return self

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # BCE
        bce_loss = self.bce(logits, y)

        # Dice (soft, on probabilities)
        probs = torch.sigmoid(logits)
        eps = 1.0
        dims = tuple(range(1, probs.ndim))
        inter = (probs * y).sum(dim=dims)
        union = probs.sum(dim=dims) + y.sum(dim=dims)
        dice_score = (2 * inter + eps) / (union + eps)
        dice_loss = (1.0 - dice_score).mean()

        return (1.0 - self.dice_w) * bce_loss + self.dice_w * dice_loss


# %% Metrics ------------------------------------------------------------------
def compute_metrics_batch(probs: torch.Tensor, y: torch.Tensor, threshold: float = 0.5):
    """Returns dict with tp, fp, fn, tn totals over the batch (as ints)."""
    pred = (probs >= threshold).float()
    tp = ((pred == 1) & (y == 1)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    tn = ((pred == 0) & (y == 0)).sum().item()
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def aggregate_metrics(cumul: dict) -> dict:
    tp, fp, fn = cumul["tp"], cumul["fp"], cumul["fn"]
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {"f1": f1, "iou": iou, "precision": prec, "recall": rec}


# %% Train / Val loops --------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler=None):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


@torch.no_grad()
def validate(model, loader, criterion, threshold: float = 0.5):
    """Compute val loss + val metrics. Returns dict with:
        - val_loss
        - val_f1_all  (over all pixels)
        - val_f1_pos  (over patches with >=1 positive pixel ONLY — fixes inflation)
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_cumul = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pos_cumul = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for x, y in tqdm(loader, desc="val", leave=False):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        n_batches += 1

        probs = torch.sigmoid(logits)
        batch_all = compute_metrics_batch(probs, y, threshold)
        for k, v in batch_all.items():
            all_cumul[k] += v

        # Restrict to positive patches only
        mask_pos = (y.sum(dim=(1, 2, 3)) > 0)
        if mask_pos.any():
            probs_pos = probs[mask_pos]
            y_pos = y[mask_pos]
            batch_pos = compute_metrics_batch(probs_pos, y_pos, threshold)
            for k, v in batch_pos.items():
                pos_cumul[k] += v

    val_loss = total_loss / max(1, n_batches)
    metrics_all = aggregate_metrics(all_cumul)
    metrics_pos = aggregate_metrics(pos_cumul)

    return {
        "val_loss": val_loss,
        "val_f1_all": metrics_all["f1"],
        "val_f1_pos": metrics_pos["f1"],
        "val_iou_pos": metrics_pos["iou"],
        "val_precision_pos": metrics_pos["precision"],
        "val_recall_pos": metrics_pos["recall"],
    }


# %% Main ---------------------------------------------------------------------
def main(patches_dir: str, output_dir: str, epochs: int = EPOCHS,
         batch_size: int = BATCH_SIZE, lr: float = LR):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    patches_dir = Path(patches_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # Load stats
    with open(patches_dir / "stats_train.json") as f:
        stats = json.load(f)
    means = np.array(stats["means"], dtype=np.float32)
    stds = np.array(stats["stds"], dtype=np.float32)
    pos_weight = float(stats["pos_weight"])
    print(f"[STAT] pos_weight={pos_weight:.1f} prevalence={stats['prevalence']:.4%}")

    # Datasets
    train_ds = HLSPatchDataset(patches_dir / "train", means, stds, augment=True)
    val_ds = HLSPatchDataset(patches_dir / "val", means, stds, augment=False)
    print(f"[DATA] train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Model
    model = smp.UnetPlusPlus(
        encoder_name=ENCODER_NAME,
        encoder_weights="imagenet",
        in_channels=IN_CHANNELS,
        classes=1,
        activation=None,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[MODEL] UNet++ {ENCODER_NAME}  in_ch={IN_CHANNELS}  params={n_params:.1f}M")

    # Loss + optim
    criterion = ComboLoss(pos_weight=pos_weight, dice_weight=DICE_WEIGHT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=LR_SCHEDULER_PATIENCE)
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    # Train loop
    log_rows = []
    best_f1_pos = -1.0
    patience_counter = 0
    checkpoint_path = output_dir / "unetpp_hls_national.pth"

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_metrics = validate(model, val_loader, criterion)

        current_lr = optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch, "train_loss": train_loss, "lr": current_lr, **val_metrics}
        log_rows.append(row)
        print(f"[E{epoch:03d}] loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
              f"F1_all={val_metrics['val_f1_all']:.3f} | F1_pos={val_metrics['val_f1_pos']:.3f} | "
              f"IoU={val_metrics['val_iou_pos']:.3f} | Rec={val_metrics['val_recall_pos']:.3f} | "
              f"lr={current_lr:.1e}")

        scheduler.step(val_metrics["val_loss"])

        # Checkpoint on best F1_pos
        if val_metrics["val_f1_pos"] > best_f1_pos:
            best_f1_pos = val_metrics["val_f1_pos"]
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "encoder_name": ENCODER_NAME,
                "in_channels": IN_CHANNELS,
                "means": means.tolist(),
                "stds": stds.tolist(),
                "pos_weight": pos_weight,
                "prevalence": stats["prevalence"],
                "band_names": stats["band_names"],
                "best_f1_pos": best_f1_pos,
                "trained_on": datetime.now().isoformat(),
            }, checkpoint_path)
            print(f"       [SAVE] Best F1_pos={best_f1_pos:.3f} -> {checkpoint_path.name}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"[STOP] Early stop @ epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    # Save log
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(output_dir / "train_log.csv", index=False)
    print(f"[DONE] Best F1_pos={best_f1_pos:.3f}  Log: {output_dir / 'train_log.csv'}")


# %% CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patches-dir", required=True)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    main(args.patches_dir, args.output_dir, args.epochs, args.batch_size, args.lr)
