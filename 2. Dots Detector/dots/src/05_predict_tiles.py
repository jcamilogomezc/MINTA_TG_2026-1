import os
import cv2
import torch
import numpy as np
from model_unet_small import SmallUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

INPUT_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
OUT_DIR = os.path.join(PROJECT_DIR, "runs", "exp_001", "pred_masks")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "braille_unet_best.pt")

os.makedirs(OUT_DIR, exist_ok=True)

USE_RGB = False
THRESH = 0.5

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

def imwrite_unicode(path, image):
    ext = os.path.splitext(path)[1]
    if ext == "":
        ext = ".png"
        path = path + ext
    ok, buffer = cv2.imencode(ext, image)
    if ok:
        buffer.tofile(path)
    return ok

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

ckpt = torch.load(MODEL_PATH, map_location=device)
model = SmallUNet(in_channels=3 if USE_RGB else 1, out_channels=1).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

for filename in sorted(os.listdir(INPUT_DIR)):
    if not filename.lower().endswith(".png"):
        continue

    img_path = os.path.join(INPUT_DIR, filename)

    if USE_RGB:
        img = imread_unicode(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"No se pudo leer: {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
    else:
        img = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"No se pudo leer: {img_path}")
            continue
        x = img.astype(np.float32) / 255.0
        x = x[None, None]

    x = torch.tensor(x, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

    pred = (probs >= THRESH).astype(np.uint8) * 255
    out_path = os.path.join(OUT_DIR, filename)
    imwrite_unicode(out_path, pred)

print("Predicciones guardadas en:", OUT_DIR)