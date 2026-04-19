import os
import torch
from model_unet_small import SmallUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "braille_unet_best.pt")
OUT_PATH = os.path.join(PROJECT_DIR, "models", "braille_unet_best.onnx")

USE_RGB = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

ckpt = torch.load(MODEL_PATH, map_location=device)
model = SmallUNet(in_channels=3 if USE_RGB else 1, out_channels=1).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

dummy = torch.randn(1, 3 if USE_RGB else 1, 256, 256).to(device)

torch.onnx.export(
    model,
    dummy,
    OUT_PATH,
    input_names=["input"],
    output_names=["logits"],
    opset_version=17,
    dynamic_axes={
        "input": {0: "batch"},
        "logits": {0: "batch"}
    }
)

print("Modelo exportado a ONNX en:", OUT_PATH)