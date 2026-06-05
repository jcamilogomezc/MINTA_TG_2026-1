"""
Entrenamiento U-Net binario: solo clase punto_braille (hueco -> fondo).
Guarda modelos en models/run_001/z0, z1, z2.
"""

import os
import json
from multiprocessing import freeze_support

import torch
from torch.utils.data import DataLoader

from dataset import BrailleSegDataset
from model_unet_small import SmallUNet
from losses import MultiClassCELoss
from multiscale import ZOOM_LEVELS, model_zoom_dir, split_path, tiles_images_dir, tiles_masks_dir

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

USE_RGB = False
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-3
NUM_WORKERS = 2

NUM_CLASSES = 2
CLASS_NAMES = ["background", "punto_braille"]
LABEL_MODE = "punto_only"
TASK_NAME = "punto_braille_binary"

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
RUN_ID = "run_001"
RUN_DIR = os.path.join(MODELS_DIR, RUN_ID)
DEFAULT_CHECKPOINT = "braille_unet_best.pt"


def train_one_zoom(zl, run_dir, device):
    zoom_run_dir = model_zoom_dir(run_dir, zl)
    os.makedirs(zoom_run_dir, exist_ok=True)

    images_dir = tiles_images_dir(PROJECT_DIR, zl)
    masks_dir = tiles_masks_dir(PROJECT_DIR, zl)
    train_split = split_path(PROJECT_DIR, "train", zl)
    val_split = split_path(PROJECT_DIR, "val", zl)

    if not os.path.isfile(train_split):
        raise FileNotFoundError(
            f"No existe split de entrenamiento: {train_split}. "
            f"Ejecuta 02_split_tiles.py después de 01_make_tiles.py."
        )

    train_ds = BrailleSegDataset(
        train_split, masks_dir, images_dir=images_dir, use_rgb=USE_RGB, label_mode=LABEL_MODE
    )
    val_ds = BrailleSegDataset(
        val_split, masks_dir, images_dir=images_dir, use_rgb=USE_RGB, label_mode=LABEL_MODE
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    model = SmallUNet(
        in_channels=3 if USE_RGB else 1,
        out_channels=NUM_CLASSES,
    ).to(device)

    criterion = MultiClassCELoss(class_weights=[1.0, 3.0]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_val = float("inf")

    config = {
        "run_id": os.path.basename(run_dir),
        "run_dir": run_dir,
        "task": TASK_NAME,
        "label_mode": LABEL_MODE,
        "zoom_level": zl.name,
        "crop_size": zl.crop_size,
        "tile_size": zl.tile_size,
        "stride": zl.stride,
        "use_rgb": USE_RGB,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "num_workers": NUM_WORKERS,
        "device": str(device),
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }

    with open(os.path.join(zoom_run_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n=== Entrenando {zl.name} | solo punto_braille (crop={zl.crop_size}) ===")
    print(f"Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)}")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=(device.type == "cuda"))
                y = y.to(device, non_blocking=(device.type == "cuda"))
                logits = model(x)
                val_loss += criterion(logits, y).item()

        val_loss /= max(1, len(val_loader))
        print(
            f"[{zl.name}] Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f}"
        )

        last_path = os.path.join(zoom_run_dir, "braille_unet_last.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": config,
            },
            last_path,
        )

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(zoom_run_dir, DEFAULT_CHECKPOINT)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": config,
                },
                best_path,
            )
            print(f"Nuevo mejor modelo {zl.name}: {best_path}")

    return best_val


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("BASE_DIR:", BASE_DIR)
    print("PROJECT_DIR:", PROJECT_DIR)
    print("RUN_DIR:", RUN_DIR)
    print("Device:", device)
    print("Tarea:", TASK_NAME)
    print(f"Niveles de zoom: {[zl.name for zl in ZOOM_LEVELS]}")

    run_summary = {
        "run_id": RUN_ID,
        "run_dir": RUN_DIR,
        "task": TASK_NAME,
        "label_mode": LABEL_MODE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "zoom_levels": {},
    }

    for zl in ZOOM_LEVELS:
        best_val = train_one_zoom(zl, RUN_DIR, device)
        run_summary["zoom_levels"][zl.name] = {"best_val_loss": best_val}

    with open(os.path.join(RUN_DIR, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print("\nEntrenamiento binario (punto_braille) finalizado.")
    print(f"Modelos guardados en: {RUN_DIR}")
    for zl in ZOOM_LEVELS:
        print(f"  - {zl.name}: {model_zoom_dir(RUN_DIR, zl)}")


if __name__ == "__main__":
    freeze_support()
    main()
