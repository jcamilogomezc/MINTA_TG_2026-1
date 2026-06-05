"""Prueba automatizada de 08_predict.py (sin GUI)."""

import os
import sys
import tempfile
import shutil

import cv2
import numpy as np
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from model_unet_small import SmallUNet
from multiscale import ZOOM_LEVELS, model_zoom_dir

import importlib.util

spec = importlib.util.spec_from_file_location(
    "predict08",
    os.path.join(SRC_DIR, "08_predict.py"),
)
predict08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predict08)


def create_dummy_run(run_dir):
    device = torch.device("cpu")
    for zl in ZOOM_LEVELS:
        zoom_dir = model_zoom_dir(run_dir, zl)
        os.makedirs(zoom_dir, exist_ok=True)
        model = SmallUNet(in_channels=1, out_channels=3)
        config = {
            "use_rgb": False,
            "num_classes": 3,
            "zoom_level": zl.name,
            "crop_size": zl.crop_size,
            "tile_size": zl.tile_size,
        }
        path = os.path.join(zoom_dir, predict08.DEFAULT_CHECKPOINT)
        torch.save(
            {
                "epoch": 1,
                "model_state_dict": model.state_dict(),
                "config": config,
            },
            path,
        )


def main():
    errors = []

    # 1) Imports y funciones auxiliares
    try:
        assert len(ZOOM_LEVELS) == 3
        img = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        tiles, df = predict08.generate_tiles_multiscale(img, "test_page", "z0")
        assert len(tiles) > 0
        assert "crop_size" in df.columns
        print("[OK] generate_tiles_multiscale")
    except Exception as exc:
        errors.append(f"generate_tiles: {exc}")

    # 2) Run temporal con modelos dummy + inferencia completa
    tmp_base = tempfile.mkdtemp(prefix="dots_predict_test_")
    try:
        run_dir = os.path.join(tmp_base, "run_test")
        create_dummy_run(run_dir)

        zoom_paths = predict08.resolve_multiscale_models(run_dir)
        assert set(zoom_paths.keys()) == {"z0", "z1", "z2"}
        print("[OK] resolve_multiscale_models")

        test_img = os.path.join(tmp_base, "test_page.png")
        cv2.imwrite(test_img, np.full((512, 512, 3), 200, dtype=np.uint8))

        old_output = predict08.OUTPUT_DIR
        predict08.OUTPUT_DIR = os.path.join(tmp_base, "inference_runs")
        os.makedirs(predict08.OUTPUT_DIR, exist_ok=True)

        device = torch.device("cpu")
        zoom_models = predict08.load_zoom_models(
            device, zoom_paths, list(predict08.ZOOM_LEVELS)
        )
        summary = predict08.process_one_image(
            test_img, zoom_models, device, list(predict08.ZOOM_LEVELS)
        )

        assert os.path.isfile(summary["pred_mask_path"])
        assert os.path.isfile(summary["points_csv_path"])
        assert summary["used_tiles_z0"] > 0
        print("[OK] process_one_image end-to-end")
        print(
            f"     tiles z0/z1/z2: "
            f"{summary['used_tiles_z0']}/{summary['used_tiles_z1']}/{summary['used_tiles_z2']}"
        )

        predict08.OUTPUT_DIR = old_output
    except Exception as exc:
        errors.append(f"e2e: {exc}")
        import traceback

        traceback.print_exc()
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)

    # 3) Estado del proyecto real
    runs = predict08.list_multiscale_runs()
    if runs:
        print(f"[INFO] Runs reales listos para inferencia: {[r[0] for r in runs]}")
    else:
        print(
            "[WARN] No hay run_XXX con braille_unet_best.pt en z0,z1,z2. "
            "Completa 04_train_unet.py antes de inferir en producción."
        )

    if errors:
        print("\nFALLÓ:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print("\nTodas las pruebas de 08_predict pasaron.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
