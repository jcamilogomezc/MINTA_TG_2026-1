"""
Evalúa combinaciones de zoom (z0, z1, z2) sin sesgo de entrenamiento.

Métricas reportadas: accuracy, precision, recall, f1.
Usa la página de TEST (IMG_0575_final), que no aparece en train ni val.
"""

import os
import sys
import argparse
import itertools
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from multiscale import (
    ZOOM_LEVELS,
    get_zoom_level,
    split_path,
    tiles_masks_dir,
    merge_tiles_probs_to_page,
    vote_multiscale_probs,
)
from eval_metrics import (
    compute_segmentation_metrics,
    get_eval_profile,
    metrics_to_dataframes,
    remap_gt_punto_only,
)
from utils import (
    ensure_dir,
    imread_unicode,
    imwrite_unicode,
    make_overlay_multiclass,
    save_mask_visualizations,
)
from model_unet_small import SmallUNet

# Reutiliza carga de modelos y predicción por tile.
from importlib import import_module

predict08 = import_module("08_predict")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
EVAL_BASE_DIR = os.path.join(PROJECT_DIR, "evaluation_runs")
RECTIFIED_DIR = os.path.join(PROJECT_DIR, "imgs_rectified")
META_CSV = os.path.join(PROJECT_DIR, "metadata", "tiles_index.csv")

DEFAULT_TEST_PAGE = "IMG_0575_final"


def infer_eval_config(zoom_models):
    """Detecta perfil de evaluación a partir de los checkpoints cargados."""
    configs = [info["config"] for info in zoom_models.values()]
    num_classes_values = [int(cfg.get("num_classes", 3)) for cfg in configs]
    if len(set(num_classes_values)) != 1:
        raise ValueError(
            "Los modelos de distintos zooms tienen num_classes distinto: "
            f"{dict(zip(zoom_models.keys(), num_classes_values))}"
        )

    ref = configs[0]
    num_classes = num_classes_values[0]
    label_mode = ref.get("label_mode")
    if label_mode is None:
        label_mode = "punto_only" if num_classes == 2 else "multiclass"

    label_modes = {cfg.get("label_mode", label_mode) for cfg in configs}
    if len(label_modes) > 1:
        raise ValueError(f"label_mode inconsistente entre zooms: {label_modes}")

    return get_eval_profile(
        label_mode=label_mode,
        num_classes=num_classes,
        class_names=ref.get("class_names"),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluación de combinaciones multiescala sin sesgo (split test)."
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Run de modelos (ej. run_002). Por defecto, el más reciente.",
    )
    parser.add_argument(
        "--page-id",
        default=DEFAULT_TEST_PAGE,
        help=f"Página a evaluar (default: {DEFAULT_TEST_PAGE}, split test).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val"],
        help="Split a usar. Recomendado: test.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Carpeta de salida. Por defecto: evaluation_runs/<run>_<timestamp>/",
    )
    return parser.parse_args()


def all_zoom_combinations():
    combos = []
    names = [zl.name for zl in ZOOM_LEVELS]
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            zls = [get_zoom_level(n) for n in combo]
            label = "+".join(n for n in combo)
            combos.append((label, zls))
    return combos


def load_split_tiles(split_name, page_id):
    frames = []
    for zl in ZOOM_LEVELS:
        split_file = split_path(PROJECT_DIR, split_name, zl)
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"No existe split: {split_file}")

        with open(split_file, "r", encoding="utf-8") as f:
            paths = [x.strip() for x in f if x.strip()]

        rows = []
        for path in paths:
            stem = os.path.splitext(os.path.basename(path))[0]
            if not stem.startswith(page_id + "__"):
                continue
            rows.append({"tile_stem": stem, "tile_path": path, "zoom_level": zl.name})

        frames.append(pd.DataFrame(rows))

    merged = pd.concat(frames, ignore_index=True)
    if len(merged) == 0:
        raise ValueError(f"No hay tiles de {page_id} en split '{split_name}'.")
    return merged


def load_page_tiles_index(page_id):
    if not os.path.isfile(META_CSV):
        raise FileNotFoundError(f"No existe metadata: {META_CSV}")
    df = pd.read_csv(META_CSV)
    return df[df["page_id"] == page_id].copy()


def find_page_image(page_id):
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        path = os.path.join(RECTIFIED_DIR, page_id + ext)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"No se encontró imagen de página en {RECTIFIED_DIR} para {page_id}"
    )


def build_page_gt_and_masks(page_id, tiles_index_df, split_name):
    z0_tiles = tiles_index_df[tiles_index_df["zoom_level"] == "z0"].copy()
    split_z0 = load_split_tiles(split_name, page_id)
    split_stems = set(split_z0["tile_stem"])

    page_h = int(z0_tiles["page_height"].iloc[0])
    page_w = int(z0_tiles["page_width"].iloc[0])
    gt_page = np.zeros((page_h, page_w), dtype=np.uint8)
    test_coverage = np.zeros((page_h, page_w), dtype=bool)
    labeled_coverage = np.zeros((page_h, page_w), dtype=bool)

    masks_dir = tiles_masks_dir(PROJECT_DIR, "z0")
    labeled_tile_count = 0
    test_tile_count = 0

    for _, row in z0_tiles.iterrows():
        stem = os.path.splitext(row["tile_name"])[0]
        if stem not in split_stems:
            continue

        test_tile_count += 1
        mask_path = os.path.join(masks_dir, stem + ".png")
        tile_mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)
        if tile_mask is None:
            tile_mask = np.zeros((int(row["tile_size"]), int(row["tile_size"])), dtype=np.uint8)

        x0 = int(row["x0"])
        y0 = int(row["y0"])
        th, tw = tile_mask.shape
        y1 = min(y0 + th, page_h)
        x1 = min(x0 + tw, page_w)
        valid_h = y1 - y0
        valid_w = x1 - x0

        region_gt = gt_page[y0:y1, x0:x1]
        tile_crop = tile_mask[:valid_h, :valid_w]
        nz = tile_crop > 0
        if np.any(nz):
            labeled_tile_count += 1
            region_gt[nz] = tile_crop[nz]
            labeled_coverage[y0:y1, x0:x1] |= nz

        test_coverage[y0:y1, x0:x1] = True

    return {
        "gt_page": gt_page,
        "test_coverage": test_coverage,
        "labeled_coverage": labeled_coverage,
        "page_height": page_h,
        "page_width": page_w,
        "test_tile_count": test_tile_count,
        "labeled_tile_count": labeled_tile_count,
    }


def predict_page_with_combo(image_bgr, page_id, combo_levels, zoom_models, device, work_dir):
    probs_list = []

    for zl in combo_levels:
        zoom_dir = os.path.join(work_dir, zl.name)
        ensure_dir(zoom_dir)
        pred_probs_dir = os.path.join(zoom_dir, "pred_probs")
        ensure_dir(pred_probs_dir)

        tiles, index_df = predict08.generate_tiles_multiscale(image_bgr, page_id, zl)
        model_info = zoom_models[zl.name]

        for tile_name, tile_img in tiles:
            probs = predict08.predict_tile_probs(
                model_info["model"], tile_img, device, use_rgb=model_info["use_rgb"]
            )
            npy_name = os.path.splitext(tile_name)[0] + ".npy"
            np.save(os.path.join(pred_probs_dir, npy_name), probs)

        avg_probs, pred_mask, _ = merge_tiles_probs_to_page(
            page_group_df=index_df,
            pred_probs_dir=pred_probs_dir,
            num_classes=model_info["num_classes"],
            zoom=zl,
        )
        probs_list.append(avg_probs)

    if len(probs_list) == 1:
        return np.argmax(probs_list[0], axis=0).astype(np.uint8), probs_list[0]

    voted_probs, pred_mask = vote_multiscale_probs(probs_list)
    return pred_mask, voted_probs


def save_confusion_csv(cm, combo_name, out_dir, class_names):
    df = pd.DataFrame(cm, index=class_names, columns=class_names)
    df.index.name = "gt \\ pred"
    path = os.path.join(out_dir, f"confusion_{combo_name.replace('+', '_')}.csv")
    df.to_csv(path, encoding="utf-8")


def plot_confusion_matrix(cm, combo_name, out_path, class_names, normalized=False):
    if normalized:
        cm_plot = cm.astype(np.float64)
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_plot, row_sums, out=np.zeros_like(cm_plot), where=row_sums > 0)
        fmt = ".2f"
        title_suffix = " (normalizada por fila / recall)"
    else:
        cm_plot = cm.astype(np.float64)
        fmt = "d"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_plot, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_plot[i, j]
            text = f"{val:{fmt}}" if normalized else f"{int(cm[i, j])}"
            color = "white" if (normalized and val > 0.5) or (not normalized and cm[i, j] > cm.max() * 0.6) else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Matriz de confusión — {combo_name}{title_suffix if normalized else ''}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_metrics_from_confusion(per_class_rows, combo_name, out_path):
    """Gráfica precision / recall / f1 por clase derivada de la matriz de confusión."""
    labels = [r["class_name"] for r in per_class_rows]
    precision = [r["precision"] for r in per_class_rows]
    recall = [r["recall"] for r in per_class_rows]
    f1 = [r["f1"] for r in per_class_rows]
    accuracy = per_class_rows[0]["accuracy"] if per_class_rows else 0.0

    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, precision, width, label="precision")
    ax.bar(x, recall, width, label="recall")
    ax.bar(x + width, f1, width, label="f1")
    ax.axhline(accuracy, color="gray", linestyle="--", linewidth=1, label=f"accuracy={accuracy:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Métricas por clase — {combo_name}")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_all_confusion_matrices(confusion_by_combo, out_dir, class_names):
    n = len(confusion_by_combo)
    if n == 0:
        return

    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (combo_name, cm) in zip(axes, confusion_by_combo.items()):
        cm_norm = cm.astype(np.float64)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums > 0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_title(combo_name, fontsize=10)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=7)

    for ax in axes[len(confusion_by_combo):]:
        ax.axis("off")

    fig.suptitle("Matrices de confusión normalizadas (región anotada)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrices_all.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(summary_df, per_class_df, out_dir, foreground_class_ids):
    combos = summary_df["combination"].tolist()
    x = np.arange(len(combos))
    width = 0.2
    metrics = ["accuracy", "precision", "recall", "f1"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        ax.bar(x + offset, summary_df[metric], width, label=metric)

    ax.set_xticks(x)
    ax.set_xticklabels(combos, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Métricas por combinación de zoom (región anotada)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison_metrics.png"), dpi=160)
    plt.close(fig)

    fg_pc = per_class_df[
        (per_class_df["eval_region"] == "labeled")
        & (per_class_df["class_id"].isin(foreground_class_ids))
    ]

    n_fg = len(foreground_class_ids)
    fig, axes = plt.subplots(1, n_fg, figsize=(7 * n_fg, 5), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, class_id in zip(axes, foreground_class_ids):
        sub = fg_pc[fg_pc["class_id"] == class_id]
        title = sub["class_name"].iloc[0] if len(sub) else str(class_id)
        xs = np.arange(len(sub))
        ax.bar(xs - width, sub["precision"], width, label="precision")
        ax.bar(xs, sub["recall"], width, label="recall")
        ax.bar(xs + width, sub["f1"], width, label="f1")
        ax.set_xticks(xs)
        ax.set_xticklabels(sub["combination"], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    for ax in axes[n_fg:]:
        ax.axis("off")

    fig.suptitle("Precision, recall y F1 por clase (región anotada)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics_per_class.png"), dpi=160)
    plt.close(fig)

    heat = summary_df.set_index("combination")[metrics]
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat.values[i, j]:.3f}", ha="center", va="center")
    ax.set_title("Heatmap: accuracy, precision, recall, f1")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics_heatmap.png"), dpi=160)
    plt.close(fig)


def write_report_md(out_dir, page_id, split_name, run_name, summary_df, gt_info, eval_config):
    best = summary_df.sort_values("f1", ascending=False).iloc[0]
    fg_label = (
        "punto_braille"
        if eval_config["label_mode"] == "punto_only"
        else "punto_braille y hueco_braille"
    )
    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Evaluación multiescala — informe\n\n")
        f.write(f"- Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"- Run de modelos: `{run_name}`\n")
        f.write(f"- Modo de evaluación: `{eval_config['label_mode']}` ")
        f.write(f"({eval_config['num_classes']} clases)\n")
        f.write(f"- Clases: {', '.join(eval_config['class_names'])}\n")
        f.write(f"- Página evaluada: `{page_id}` (split `{split_name}`)\n")
        f.write(
            f"- Tiles test en página: {gt_info['test_tile_count']} "
            f"(con anotación: {gt_info['labeled_tile_count']})\n"
        )
        f.write(
            "\n> La página de test no se usó en entrenamiento "
            "(train=IMG_0576, val=IMG_0577, test=IMG_0575).\n\n"
        )
        f.write("## Mejor combinación (F1 macro foreground, región anotada)\n\n")
        f.write(f"- **{best['combination']}**\n")
        f.write(f"- Accuracy: {best['accuracy']:.4f}\n")
        f.write(f"- Precision: {best['precision']:.4f}\n")
        f.write(f"- Recall: {best['recall']:.4f}\n")
        f.write(f"- F1: {best['f1']:.4f}\n\n")
        f.write("## Métricas reportadas\n\n")
        f.write("- **Accuracy**: exactitud por píxel\n")
        f.write(f"- **Precision / Recall / F1**: promedio macro sobre {fg_label}\n\n")
        f.write("## Archivos generados\n\n")
        f.write("- `metrics_summary.csv`\n")
        f.write("- `metrics_per_class.csv`\n")
        f.write("- `comparison_metrics.png`\n")
        f.write("- `metrics_per_class.png`\n")
        f.write("- `metrics_heatmap.png`\n")
        f.write("- `confusion_<combo>.png` / `confusion_<combo>_normalized.png`\n")
        f.write("- `confusion_<combo>.csv`\n")
        f.write("- `metrics_from_cm_<combo>.png` — precision/recall/f1 por clase\n")
        f.write("- `confusion_matrices_all.png` — panel comparativo\n")
        f.write("- `overlay_<combo>.png`\n")
        f.write("- `pred_mask_<combo>_color.png`\n")


def main():
    args = parse_args()
    combos = all_zoom_combinations()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    zoom_model_paths = predict08.resolve_multiscale_models(args.model)
    run_name = os.path.basename(os.path.dirname(zoom_model_paths["z0"]))
    if run_name in ("z0", "z1", "z2"):
        run_name = os.path.basename(os.path.dirname(os.path.dirname(zoom_model_paths["z0"])))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or os.path.join(EVAL_BASE_DIR, f"{run_name}_{args.page_id}_{timestamp}")
    ensure_dir(out_dir)
    work_dir = os.path.join(out_dir, "workspace")
    ensure_dir(work_dir)

    print(f"Salida: {out_dir}")
    print(f"Página: {args.page_id} | Split: {args.split}")
    print(f"Combinaciones a evaluar: {len(combos)}")

    page_image_path = find_page_image(args.page_id)
    image = imread_unicode(page_image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer: {page_image_path}")

    tiles_index = load_page_tiles_index(args.page_id)
    gt_info = build_page_gt_and_masks(args.page_id, tiles_index, args.split)
    gt_page_raw = gt_info["gt_page"]

    save_mask_visualizations(
        gt_page_raw,
        os.path.join(out_dir, f"{args.page_id}_gt_mask"),
    )

    zoom_models = predict08.load_zoom_models(device, zoom_model_paths, list(ZOOM_LEVELS))
    eval_config = infer_eval_config(zoom_models)

    if eval_config["label_mode"] == "punto_only":
        gt_page = remap_gt_punto_only(gt_page_raw)
        save_mask_visualizations(
            gt_page,
            os.path.join(out_dir, f"{args.page_id}_gt_eval_mask"),
        )
        print(
            "Modo evaluación: punto_only (GT remapeado: hueco_braille -> fondo)"
        )
    else:
        gt_page = gt_page_raw
        print("Modo evaluación: multiclass (3 clases)")

    print(
        f"Clases: {eval_config['class_names']} | "
        f"Foreground para macro: {eval_config['foreground_classes']}"
    )

    summary_rows = []
    per_class_rows = []
    confusion_by_combo = {}

    for combo_name, combo_levels in combos:
        print(f"\nEvaluando combinación: {combo_name}")
        pred_mask, _ = predict_page_with_combo(
            image_bgr=image,
            page_id=args.page_id,
            combo_levels=combo_levels,
            zoom_models=zoom_models,
            device=device,
            work_dir=os.path.join(work_dir, combo_name.replace("+", "_")),
        )

        save_mask_visualizations(
            pred_mask,
            os.path.join(out_dir, f"pred_mask_{combo_name.replace('+', '_')}"),
        )

        overlay = make_overlay_multiclass(image, pred_mask, alpha=0.35)
        if overlay is not None:
            imwrite_unicode(
                os.path.join(out_dir, f"overlay_{combo_name.replace('+', '_')}.png"),
                overlay,
            )

        for region_name, mask in [
            ("labeled", gt_info["labeled_coverage"]),
            ("test_tiles", gt_info["test_coverage"]),
        ]:
            if not np.any(mask):
                continue

            metrics = compute_segmentation_metrics(
                pred_mask,
                gt_page,
                num_classes=eval_config["num_classes"],
                eval_mask=mask,
                class_names=eval_config["class_names"],
                foreground_classes=eval_config["foreground_classes"],
            )
            summary, per_class = metrics_to_dataframes(combo_name, metrics, region_name)
            summary_rows.append(summary)
            per_class_rows.extend(per_class)

            if region_name == "labeled":
                combo_key = combo_name.replace("+", "_")
                cm = metrics["confusion_matrix"]
                confusion_by_combo[combo_name] = cm

                save_confusion_csv(cm, combo_name, out_dir, eval_config["class_names"])
                plot_confusion_matrix(
                    cm,
                    combo_name,
                    os.path.join(out_dir, f"confusion_{combo_key}.png"),
                    eval_config["class_names"],
                    normalized=False,
                )
                plot_confusion_matrix(
                    cm,
                    combo_name,
                    os.path.join(out_dir, f"confusion_{combo_key}_normalized.png"),
                    eval_config["class_names"],
                    normalized=True,
                )
                plot_metrics_from_confusion(
                    metrics["per_class"],
                    combo_name,
                    os.path.join(out_dir, f"metrics_from_cm_{combo_key}.png"),
                )

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_cols = ["combination", "eval_region", "accuracy", "precision", "recall", "f1", "total_pixels"]
    per_class_cols = [
        "combination", "eval_region", "class_id", "class_name",
        "accuracy", "precision", "recall", "f1", "support_gt_pixels",
    ]

    summary_df[summary_cols].to_csv(
        os.path.join(out_dir, "metrics_summary.csv"), index=False, encoding="utf-8"
    )
    per_class_df[per_class_cols].to_csv(
        os.path.join(out_dir, "metrics_per_class.csv"), index=False, encoding="utf-8"
    )

    labeled_summary = summary_df[summary_df["eval_region"] == "labeled"].copy()
    labeled_per_class = per_class_df[per_class_df["eval_region"] == "labeled"].copy()
    if len(labeled_summary) > 0:
        plot_metric_bars(
            labeled_summary,
            labeled_per_class,
            out_dir,
            eval_config["foreground_classes"],
        )
        plot_all_confusion_matrices(
            confusion_by_combo, out_dir, eval_config["class_names"]
        )

    write_report_md(
        out_dir, args.page_id, args.split, run_name, labeled_summary, gt_info, eval_config
    )

    print("\n=== Resultados (región anotada) ===")
    print(
        labeled_summary.sort_values("f1", ascending=False)[
            ["combination", "accuracy", "precision", "recall", "f1"]
        ].to_string(index=False)
    )
    print(f"\nInforme guardado en: {out_dir}")

    for info in zoom_models.values():
        del info["model"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
