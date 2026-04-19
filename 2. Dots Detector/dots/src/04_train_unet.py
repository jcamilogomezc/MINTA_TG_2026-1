import os
import json
from multiprocessing import freeze_support

import torch
from torch.utils.data import DataLoader

from dataset import BrailleSegDataset
from model_unet_small import SmallUNet
from losses import BCEDiceLoss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

USE_RGB = False
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
NUM_WORKERS = 0   # en Windows empieza con 0; luego puedes probar 2
USE_AMP = True

MASK_DIR = os.path.join(PROJECT_DIR, "tiles", "masks")
TRAIN_SPLIT = os.path.join(PROJECT_DIR, "splits", "train.txt")
VAL_SPLIT = os.path.join(PROJECT_DIR, "splits", "val.txt")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_AMP and device.type == "cuda"

    print("BASE_DIR:", BASE_DIR)
    print("PROJECT_DIR:", PROJECT_DIR)
    print("Device:", device)
    print("AMP activado:", use_amp)
    print("NUM_WORKERS:", NUM_WORKERS)

    if not os.path.exists(TRAIN_SPLIT):
        raise FileNotFoundError(f"No existe TRAIN_SPLIT: {TRAIN_SPLIT}")
    if not os.path.exists(VAL_SPLIT):
        raise FileNotFoundError(f"No existe VAL_SPLIT: {VAL_SPLIT}")
    if not os.path.exists(MASK_DIR):
        raise FileNotFoundError(f"No existe MASK_DIR: {MASK_DIR}")

    train_ds = BrailleSegDataset(TRAIN_SPLIT, MASK_DIR, use_rgb=USE_RGB)
    val_ds = BrailleSegDataset(VAL_SPLIT, MASK_DIR, use_rgb=USE_RGB)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    model = SmallUNet(in_channels=3 if USE_RGB else 1, out_channels=1).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val = float("inf")

    config = {
        "use_rgb": USE_RGB,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "num_workers": NUM_WORKERS,
        "device": str(device),
        "use_amp": use_amp
    }

    with open(os.path.join(MODELS_DIR, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=(device.type == "cuda"))
                y = y.to(device, non_blocking=(device.type == "cuda"))

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)

                val_loss += loss.item()

        val_loss /= max(1, len(val_loader))

        print(f"Epoch {epoch + 1}/{EPOCHS} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        last_path = os.path.join(MODELS_DIR, "braille_unet_last.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": config
        }, last_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(MODELS_DIR, "braille_unet_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": config
            }, best_path)
            print(f"Nuevo mejor modelo guardado en: {best_path}")

    print("Entrenamiento finalizado.")

if __name__ == "__main__":
    freeze_support()
    main()