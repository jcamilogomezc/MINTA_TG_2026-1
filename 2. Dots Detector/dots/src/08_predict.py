import os
import sys
import argparse
import traceback
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import pandas as pd
import torch

from multiscale import (
    ZOOM_LEVELS,
    compute_tile_positions,
    extract_tile_from_image,
    get_zoom_level,
    merge_tiles_probs_to_page,
    model_zoom_dir,
    vote_multiscale_probs,
)
from utils import (
    ensure_dir,
    imread_unicode,
    imwrite_unicode,
    tile_name_from_coords,
    make_overlay_multiclass,
    connected_components_to_df_by_class,
    save_mask_visualizations,
)

from model_unet_small import SmallUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "inference_runs")
DEFAULT_CHECKPOINT = "braille_unet_best.pt"

MIN_AREA = 5
MAX_AREA = 5000
NUM_CLASSES = 3

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_multiscale_runs(models_dir=MODELS_DIR, required_zoom_names=None):
    if required_zoom_names is None:
        required_zoom_names = {zl.name for zl in ZOOM_LEVELS}
    else:
        required_zoom_names = set(required_zoom_names)

    runs = []
    if not os.path.isdir(models_dir):
        return runs

    for name in sorted(os.listdir(models_dir)):
        run_path = os.path.join(models_dir, name)
        if not os.path.isdir(run_path):
            continue

        zoom_paths = {}
        for zl in ZOOM_LEVELS:
            best_path = os.path.join(model_zoom_dir(run_path, zl), DEFAULT_CHECKPOINT)
            if os.path.isfile(best_path):
                zoom_paths[zl.name] = best_path

        if required_zoom_names.issubset(zoom_paths.keys()):
            runs.append((name, run_path, zoom_paths))

    return runs


def find_latest_multiscale_run(models_dir=MODELS_DIR, required_zoom_names=None):
    runs = list_multiscale_runs(models_dir, required_zoom_names)
    if not runs:
        needed = ", ".join(sorted(required_zoom_names or {zl.name for zl in ZOOM_LEVELS}))
        raise FileNotFoundError(
            f"No hay runs con modelos para: {needed}. "
            f"Ejecuta 04_train_unet.py o indica --model run_XXX."
        )

    def newest_mtime(run_item):
        _, _, zoom_paths = run_item
        selected = [zoom_paths[z] for z in (required_zoom_names or zoom_paths.keys()) if z in zoom_paths]
        return max(os.path.getmtime(p) for p in selected)

    return max(runs, key=newest_mtime)


def resolve_multiscale_models(model_arg=None, required_zoom_names=None):
    if required_zoom_names is None:
        required_zoom_names = {zl.name for zl in ZOOM_LEVELS}

    def filter_paths(all_paths):
        missing = required_zoom_names - set(all_paths.keys())
        if missing:
            raise FileNotFoundError(
                f"Faltan modelos para: {', '.join(sorted(missing))}"
            )
        return {name: all_paths[name] for name in sorted(required_zoom_names, key=lambda n: int(n[1:]))}

    if model_arg is None or str(model_arg).strip() == "":
        name, run_path, zoom_paths = find_latest_multiscale_run(
            required_zoom_names=required_zoom_names
        )
        print(f"Run multiescala más reciente: {name}")
        return filter_paths(zoom_paths)

    model_arg = str(model_arg).strip()
    candidates = [
        model_arg,
        os.path.join(PROJECT_DIR, model_arg),
        os.path.join(MODELS_DIR, model_arg),
    ]

    for candidate in candidates:
        if os.path.isdir(candidate):
            zoom_paths = {}
            for zl in ZOOM_LEVELS:
                best_path = os.path.join(model_zoom_dir(candidate, zl), DEFAULT_CHECKPOINT)
                if os.path.isfile(best_path):
                    zoom_paths[zl.name] = os.path.abspath(best_path)

            return filter_paths(zoom_paths)

    available = list_multiscale_runs(required_zoom_names=required_zoom_names)
    hint = "\n".join(f"  - {name}" for name, _, _ in available)
    raise FileNotFoundError(
        f"No se encontró run multiescala: {model_arg}\n"
        f"Runs disponibles:\n{hint if hint else '  (ninguno)'}"
    )


def parse_selected_zooms(zoom_args):
    if not zoom_args:
        return list(ZOOM_LEVELS)

    selected_names = []
    for raw in zoom_args:
        zl = get_zoom_level(str(raw).strip())
        if zl.name not in selected_names:
            selected_names.append(zl.name)

    return [zl for zl in ZOOM_LEVELS if zl.name in selected_names]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inferencia multiescala con votación (z0, z1, z2).",
        epilog=(
            "Ejemplos:\n"
            '  python "2. Dots Detector/dots/src/08_predict.py" -m run_002 -i "imagen.png"\n'
            '  python "2. Dots Detector/dots/src/08_predict.py" -m run_002 -z z0 -i "imagen.png"\n'
            '  python "2. Dots Detector/dots/src/08_predict.py" -m run_002 -z z0 z2 -i "imagen.png"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Carpeta run_XXX con subcarpetas z0/z1/z2. Por defecto, el run más reciente.",
    )
    parser.add_argument(
        "-i",
        "--image",
        action="append",
        default=None,
        help="Ruta a imagen (repetible). Recomendado en terminal integrada.",
    )
    parser.add_argument(
        "-d",
        "--input-dir",
        default=None,
        help="Carpeta con imágenes a procesar.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Abrir selector gráfico de archivos (puede fallar en terminal integrada).",
    )
    parser.add_argument(
        "-z",
        "--zoom",
        nargs="+",
        choices=[zl.name for zl in ZOOM_LEVELS],
        default=None,
        help="Niveles de zoom a usar: z0, z1, z2 (uno o más). Por defecto: todos.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Lista runs multiescala disponibles y termina.",
    )
    return parser.parse_args()


def select_images():
    print("Abriendo selector de imágenes (si no aparece, usa -i o --input-dir)...")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update_idletasks()
    root.lift()
    root.focus_force()

    files = filedialog.askopenfilenames(
        title="Selecciona una o varias imágenes",
        filetypes=[
            ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("Todos los archivos", "*.*"),
        ],
    )

    root.destroy()
    return list(files)


def images_from_dir(directory):
    directory = os.path.abspath(directory.strip())
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"No existe la carpeta: {directory}")

    paths = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in VALID_EXTS:
            paths.append(os.path.abspath(path))

    if not paths:
        raise FileNotFoundError(f"No hay imágenes válidas en: {directory}")

    return paths


def load_model(device, model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No existe el modelo: {model_path}")

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)

    config = checkpoint.get("config", {})
    use_rgb = bool(config.get("use_rgb", False))
    num_classes = int(config.get("num_classes", NUM_CLASSES))

    model = SmallUNet(
        in_channels=3 if use_rgb else 1,
        out_channels=num_classes,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, use_rgb, num_classes, config


def load_zoom_models(device, zoom_model_paths, selected_zoom_levels):
    models = {}
    for zl in selected_zoom_levels:
        model, use_rgb, num_classes, config = load_model(device, zoom_model_paths[zl.name])
        models[zl.name] = {
            "model": model,
            "use_rgb": use_rgb,
            "num_classes": num_classes,
            "config": config,
            "path": zoom_model_paths[zl.name],
        }
    return models


def normalize_image_for_model(image_bgr, use_rgb=False):
    if use_rgb:
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        image = gray.astype(np.float32) / 255.0
        image = image[None, :, :]
    return image


def generate_tiles_multiscale(image_bgr, page_id, zoom):
    zl = get_zoom_level(zoom)
    h, w = image_bgr.shape[:2]
    ys = compute_tile_positions(h, zl)
    xs = compute_tile_positions(w, zl)

    tiles = []
    rows = []

    for y0 in ys:
        for x0 in xs:
            tile = extract_tile_from_image(image_bgr, x0, y0, zl)
            tile_name = tile_name_from_coords(page_id, x0, y0, ext=".png")
            tiles.append((tile_name, tile))
            rows.append(
                {
                    "tile_name": tile_name,
                    "page_id": page_id,
                    "zoom_level": zl.name,
                    "x0": int(x0),
                    "y0": int(y0),
                    "crop_size": int(zl.crop_size),
                    "tile_size": int(zl.tile_size),
                    "stride": int(zl.stride),
                    "page_width": int(w),
                    "page_height": int(h),
                }
            )

    return tiles, pd.DataFrame(rows)


def predict_tile_probs(model, tile_bgr, device, use_rgb=False):
    arr = normalize_image_for_model(tile_bgr, use_rgb=use_rgb)
    x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    return probs


def save_tile_predictions(tiles, model, device, pred_probs_dir, use_rgb=False):
    ensure_dir(pred_probs_dir)

    for tile_name, tile_img in tiles:
        probs = predict_tile_probs(model, tile_img, device, use_rgb=use_rgb)
        npy_name = os.path.splitext(tile_name)[0] + ".npy"
        np.save(os.path.join(pred_probs_dir, npy_name), probs)


def draw_points_overlay_multiclass(image_bgr, points_df):
    out = image_bgr.copy()

    if points_df is None or len(points_df) == 0:
        return out

    for _, row in points_df.iterrows():
        x = int(round(row["cx"]))
        y = int(round(row["cy"]))
        class_id = int(row["class_id"])

        if class_id == 1:
            color = (0, 255, 0)
        elif class_id == 2:
            color = (255, 255, 0)
        else:
            color = (255, 255, 255)

        cv2.circle(out, (x, y), 3, color, -1)

    return out


def process_one_zoom(image_bgr, page_id, zoom, model_info, run_dir, device):
    zl = get_zoom_level(zoom)
    zoom_dir = os.path.join(run_dir, zl.name)
    tiles_dir = os.path.join(zoom_dir, "tiles")
    pred_probs_dir = os.path.join(zoom_dir, "pred_probs")
    merged_dir = os.path.join(zoom_dir, "merged")

    for d in [zoom_dir, tiles_dir, pred_probs_dir, merged_dir]:
        ensure_dir(d)

    tiles, index_df = generate_tiles_multiscale(image_bgr, page_id, zl)

    for tile_name, tile_img in tiles:
        imwrite_unicode(os.path.join(tiles_dir, tile_name), tile_img)

    index_df["tile_path"] = index_df["tile_name"].apply(
        lambda name: os.path.join(tiles_dir, name)
    )
    index_df.to_csv(os.path.join(zoom_dir, "tiles_index.csv"), index=False, encoding="utf-8")

    save_tile_predictions(
        tiles=tiles,
        model=model_info["model"],
        device=device,
        pred_probs_dir=pred_probs_dir,
        use_rgb=model_info["use_rgb"],
    )

    avg_probs, pred_mask, used_tiles = merge_tiles_probs_to_page(
        page_group_df=index_df,
        pred_probs_dir=pred_probs_dir,
        num_classes=model_info["num_classes"],
        zoom=zl,
    )

    save_mask_visualizations(
        pred_mask,
        os.path.join(merged_dir, f"{page_id}_pred_mask"),
    )

    return {
        "zoom_level": zl.name,
        "used_tiles": int(used_tiles),
        "avg_probs": avg_probs,
        "pred_mask": pred_mask,
        "merged_dir": merged_dir,
    }


def process_one_image(image_path, zoom_models, device, selected_zoom_levels):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    run_dir = os.path.join(OUTPUT_DIR, image_name)
    merged_dir = os.path.join(run_dir, "merged")
    overlays_dir = os.path.join(run_dir, "overlays")
    points_dir = os.path.join(run_dir, "points")

    for d in [run_dir, merged_dir, overlays_dir, points_dir]:
        ensure_dir(d)

    image = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer imagen: {image_path}")

    zoom_results = []
    probs_for_vote = []

    for zl in selected_zoom_levels:
        print(f"  [{zl.name}] generando tiles y prediciendo...")
        result = process_one_zoom(
            image_bgr=image,
            page_id=image_name,
            zoom=zl,
            model_info=zoom_models[zl.name],
            run_dir=run_dir,
            device=device,
        )
        zoom_results.append(result)
        probs_for_vote.append(result["avg_probs"])

    shapes = {p.shape for p in probs_for_vote}
    if len(shapes) != 1:
        raise ValueError(
            f"Los mapas de probabilidad no tienen el mismo tamaño entre zooms: {shapes}"
        )

    zoom_suffix = "_".join(zl.name for zl in selected_zoom_levels)
    if len(selected_zoom_levels) == 1:
        final_probs = probs_for_vote[0]
        pred_mask = zoom_results[0]["pred_mask"]
        output_tag = selected_zoom_levels[0].name
    else:
        final_probs, pred_mask = vote_multiscale_probs(probs_for_vote)
        output_tag = f"voted_{zoom_suffix}"

    pred_mask_path = os.path.join(merged_dir, f"{image_name}_pred_mask_{output_tag}.png")
    save_mask_visualizations(
        pred_mask,
        os.path.join(merged_dir, f"{image_name}_pred_mask_{output_tag}"),
    )

    ref_zoom = selected_zoom_levels[0].name
    num_classes = zoom_models[ref_zoom]["num_classes"]
    for class_id in range(num_classes):
        class_prob_u8 = np.clip(final_probs[class_id] * 255.0, 0, 255).astype(np.uint8)
        imwrite_unicode(
            os.path.join(merged_dir, f"{image_name}_prob_class_{class_id}_{output_tag}.png"),
            class_prob_u8,
        )

    overlay_mask = make_overlay_multiclass(image, pred_mask, alpha=0.30)
    imwrite_unicode(
        os.path.join(overlays_dir, f"{image_name}_overlay_mask_{output_tag}.png"),
        overlay_mask,
    )

    points_1 = connected_components_to_df_by_class(
        pred_mask, class_id=1, min_area=MIN_AREA, max_area=MAX_AREA
    )
    points_2 = connected_components_to_df_by_class(
        pred_mask, class_id=2, min_area=MIN_AREA, max_area=MAX_AREA
    )

    if len(points_1) == 0 and len(points_2) == 0:
        points_df = pd.DataFrame(
            columns=[
                "class_id",
                "class_name",
                "component_id",
                "cx",
                "cy",
                "area",
                "x",
                "y",
                "w",
                "h",
            ]
        )
    else:
        points_df = pd.concat([points_1, points_2], ignore_index=True)

    points_csv_path = os.path.join(points_dir, f"{image_name}_points_{output_tag}.csv")
    points_df.to_csv(points_csv_path, index=False, encoding="utf-8")

    points_overlay = draw_points_overlay_multiclass(image, points_df)
    imwrite_unicode(
        os.path.join(overlays_dir, f"{image_name}_overlay_points_{output_tag}.png"),
        points_overlay,
    )

    summary = {
        "image_path": image_path,
        "run_dir": run_dir,
        "zoom_levels": zoom_suffix,
        "num_punto_braille": int((points_df["class_id"] == 1).sum()) if len(points_df) else 0,
        "num_hueco_braille": int((points_df["class_id"] == 2).sum()) if len(points_df) else 0,
        "pred_mask_path": pred_mask_path,
        "points_csv_path": points_csv_path,
    }
    for result in zoom_results:
        summary[f"used_tiles_{result['zoom_level']}"] = result["used_tiles"]

    return summary


def collect_image_paths(cli_images, input_dir=None, use_gui=False):
    if cli_images:
        paths = []
        for raw in cli_images:
            path = os.path.abspath(raw.strip())
            if not os.path.isfile(path):
                raise FileNotFoundError(f"No existe la imagen: {path}")
            if os.path.splitext(path)[1].lower() not in VALID_EXTS:
                raise ValueError(f"Extensión no válida: {path}")
            paths.append(path)
        return paths

    if input_dir:
        return images_from_dir(input_dir)

    if use_gui:
        try:
            return select_images()
        except tk.TclError as exc:
            raise RuntimeError(
                "No se pudo abrir el selector gráfico. "
                "Indica imágenes con -i o una carpeta con --input-dir."
            ) from exc

    default_dir = os.path.join(PROJECT_DIR, "imgs_rectified")
    if os.path.isdir(default_dir):
        try:
            paths = images_from_dir(default_dir)
            print(f"Usando {len(paths)} imagen(es) de: {default_dir}")
            return paths
        except FileNotFoundError:
            pass

    raise RuntimeError(
        "Debes indicar imágenes con -i, una carpeta con --input-dir, "
        "o usar --gui para abrir el selector gráfico."
    )


def main():
    print("Iniciando inferencia multiescala...", flush=True)
    args = parse_args()

    if args.list_models:
        runs = list_multiscale_runs()
        if not runs:
            print("No hay runs multiescala completos (z0+z1+z2 con braille_unet_best.pt).")
        else:
            print("Runs multiescala disponibles:")
            for name, run_path, zoom_paths in runs:
                print(f"  {name} -> {run_path}")
                for zl in ZOOM_LEVELS:
                    print(f"    {zl.name}: {zoom_paths[zl.name]}")
        sys.exit(0)

    try:
        selected_files = collect_image_paths(
            args.image, input_dir=args.input_dir, use_gui=args.gui
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        print(
            '\nEjemplo:\n'
            '  python "2. Dots Detector/dots/src/08_predict.py" -m run_002 '
            '-i "2. Dots Detector/dots/imgs_rectified/IMG_0596_final.png"'
        )
        sys.exit(1)

    if not selected_files:
        print("No se seleccionaron imágenes.")
        print(
            'Indica al menos una con -i o una carpeta con --input-dir:\n'
            '  python "2. Dots Detector/dots/src/08_predict.py" -m run_002 '
            '-i "ruta/imagen.png"'
        )
        sys.exit(1)

    selected_files = [f for f in selected_files if os.path.splitext(f)[1].lower() in VALID_EXTS]
    if not selected_files:
        print("No se seleccionaron archivos de imagen válidos.")
        sys.exit(1)

    print(f"Imágenes a procesar ({len(selected_files)}):", flush=True)
    for path in selected_files:
        print(f"  - {path}")

    selected_zoom_levels = parse_selected_zooms(args.zoom)
    selected_zoom_names = {zl.name for zl in selected_zoom_levels}
    print(
        f"Niveles de zoom seleccionados: {', '.join(zl.name for zl in selected_zoom_levels)}",
        flush=True,
    )

    zoom_model_paths = resolve_multiscale_models(
        args.model, required_zoom_names=selected_zoom_names
    )

    ensure_dir(OUTPUT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    print("Modelos a cargar:", flush=True)
    for zl in selected_zoom_levels:
        print(f"  {zl.name}: {zoom_model_paths[zl.name]}")

    zoom_models = load_zoom_models(device, zoom_model_paths, selected_zoom_levels)

    all_summaries = []
    errors = []

    for image_path in selected_files:
        print(f"\nProcesando: {image_path}", flush=True)
        try:
            summary = process_one_image(
                image_path, zoom_models, device, selected_zoom_levels
            )
            all_summaries.append(summary)
            mode = (
                f"votación {summary['zoom_levels']}"
                if len(selected_zoom_levels) > 1
                else selected_zoom_levels[0].name
            )
            print(
                f"OK ({mode}) -> punto_braille: {summary['num_punto_braille']} | "
                f"hueco_braille: {summary['num_hueco_braille']}"
            )
        except Exception:
            errors.append((image_path, traceback.format_exc()))
            print(f"ERROR en: {image_path}")
            traceback.print_exc()

    pd.DataFrame(all_summaries).to_csv(
        os.path.join(OUTPUT_DIR, "summary.csv"), index=False, encoding="utf-8"
    )

    if errors:
        pd.DataFrame(errors, columns=["image_path", "error"]).to_csv(
            os.path.join(OUTPUT_DIR, "errors.csv"),
            index=False,
            encoding="utf-8",
        )

    print("\nProceso finalizado.")
    print(f"Imágenes OK: {len(all_summaries)}")
    print(f"Errores: {len(errors)}")
    print(f"Resultados en: {OUTPUT_DIR}")

    for info in zoom_models.values():
        del info["model"]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    sys.exit(0)


if __name__ == "__main__":
    main()
