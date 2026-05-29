import os
import json
from multiprocessing import freeze_support

import torch
from torch.utils.data import DataLoader

from dataset import BrailleSegDataset
from model_unet_small import SmallUNet
from losses import MultiClassCELoss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

USE_RGB = False
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-3
NUM_WORKERS = 2

NUM_CLASSES = 3
CLASS_NAMES = ["background", "punto_braille", "hueco_braille"]

MASK_DIR = os.path.join(PROJECT_DIR, "tiles", "masks")
IMAGES_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
TRAIN_SPLIT = os.path.join(PROJECT_DIR, "splits", "train.txt")
VAL_SPLIT = os.path.join(PROJECT_DIR, "splits", "val.txt")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

def create_run_dir(models_dir):
    os.makedirs(models_dir, exist_ok=True)
    run_ids = []
    for name in os.listdir(models_dir):
        if not name.startswith("run_"):
            continue
        suffix = name[4:]
        if suffix.isdigit() and os.path.isdir(os.path.join(models_dir, name)):
            run_ids.append(int(suffix))

    next_id = max(run_ids, default=0) + 1
    run_dir = os.path.join(models_dir, f"run_{next_id:03d}")
    os.makedirs(run_dir, exist_ok=False)
    return run_dir

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    run_dir = create_run_dir(MODELS_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("BASE_DIR:", BASE_DIR)
    print("PROJECT_DIR:", PROJECT_DIR)
    print("RUN_DIR:", run_dir)
    print("Device:", device)

    train_ds = BrailleSegDataset(TRAIN_SPLIT, MASK_DIR, images_dir=IMAGES_DIR, use_rgb=USE_RGB)
    val_ds = BrailleSegDataset(VAL_SPLIT, MASK_DIR, images_dir=IMAGES_DIR, use_rgb=USE_RGB)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    model = SmallUNet(
        in_channels=3 if USE_RGB else 1,
        out_channels=NUM_CLASSES
    ).to(device)

    criterion = MultiClassCELoss(class_weights=[1.0, 3.0, 3.0]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val = float("inf")

    config = {
        "run_id": os.path.basename(run_dir),
        "run_dir": run_dir,
        "use_rgb": USE_RGB,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "num_workers": NUM_WORKERS,
        "device": str(device),
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES
    }

    with open(os.path.join(run_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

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
                loss = criterion(logits, y)
                val_loss += loss.item()

        val_loss /= max(1, len(val_loader))

        print(f"Epoch {epoch + 1}/{EPOCHS} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        last_path = os.path.join(run_dir, "braille_unet_last.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": config
        }, last_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(run_dir, "braille_unet_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": config
            }, best_path)
            print(f"Nuevo mejor modelo guardado en: {best_path}")

    print("Entrenamiento finalizado.")
    print(f"Modelos guardados en: {run_dir}")

if __name__ == "__main__":
    freeze_support()
    main()