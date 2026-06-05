#!/usr/bin/env python3
"""
Post-procesa predicciones CSV (punto_braille / hueco_braille) y transcribe a texto
en braille español (grado 1).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LinearRegression, RANSACRegressor

# Braille español grado 1: posiciones 1-6 -> letra
BRAILLE_MAP_ES: dict[tuple[int, ...], str] = {
    (1,): "a",
    (1, 2): "b",
    (1, 4): "c",
    (1, 4, 5): "d",
    (1, 5): "e",
    (1, 2, 4): "f",
    (1, 2, 4, 5): "g",
    (1, 2, 5): "h",
    (2, 4): "i",
    (2, 4, 5): "j",
    (1, 3): "k",
    (1, 2, 3): "l",
    (1, 3, 4): "m",
    (1, 3, 4, 5): "n",
    (1, 3, 5): "o",
    (1, 2, 3, 4): "p",
    (1, 2, 3, 4, 5): "q",
    (1, 2, 3, 5): "r",
    (2, 3, 4): "s",
    (2, 3, 4, 5): "t",
    (1, 3, 6): "u",
    (1, 2, 3, 6): "v",
    (2, 4, 5, 6): "w",
    (1, 3, 4, 6): "x",
    (1, 3, 4, 5, 6): "y",
    (1, 3, 5, 6): "z",
    (1, 2, 3, 5, 6): "á",
    (2, 3, 4, 6): "é",
    (3, 4): "í",
    (1, 3, 6): "ú",
    (2,): ",",
    (2, 3): ";",
    (2, 5): ":",
    (2, 5, 6): ".",
    (2, 6): "?",
    (3, 6): "!",
    (4,): "'",
    (4, 5): "-",
    (4, 5, 6): "“",
    (5,): '"',
    (5, 6): "”",
    (6,): "may",
    (3, 4, 5, 6): "num",
    (): " ",
}

EDGE_PERCENTILE = 8.0
OUTER_POINT_COUNT = 40
MIN_EDGE_POINTS = 20
RANSAC_MIN_SAMPLES = 0.5
RANSAC_RESIDUAL_SCALE = 2.0
MIN_AREA_PUNTO = 20
MIN_AREA_HUECO = 20
CONFLICT_DISTANCE_PX = 12.0


@dataclass
class BrailleCell:
    line: int
    cell_row: int
    cell_col: int
    center_x: float
    center_y: float
    raised_dots: tuple[int, ...]
    char: str
    n_puntos: int
    n_huecos: int


def load_predictions(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"cx", "cy", "class_name", "area"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Columnas requeridas ausentes: {sorted(missing)}")
    df = df[df["class_name"].isin(["punto_braille", "hueco_braille"])].copy()
    if df.empty:
        raise ValueError("No hay detecciones de punto_braille ni hueco_braille.")
    return df.reset_index(drop=True)


def filter_by_area(df: pd.DataFrame, min_area: float, iqr_scale: float = 1.5) -> pd.DataFrame:
    parts = []
    for class_name, grp in df.groupby("class_name"):
        q1, q3 = grp["area"].quantile([0.25, 0.75])
        iqr = max(q3 - q1, 1.0)
        lo = max(min_area, q1 - iqr_scale * iqr)
        hi = q3 + iqr_scale * iqr
        kept = grp[(grp["area"] >= lo) & (grp["area"] <= hi)].copy()
        parts.append(kept)
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()


def filter_unsupported_puntos(df: pd.DataFrame, x_pitch: float, y_pitch: float) -> pd.DataFrame:
    """Elimina relieves aislados sin vecinos cercanos (probables falsos positivos)."""
    if df.empty:
        return df
    radius = max(x_pitch, y_pitch) * 2.2
    coords = df[["cx", "cy"]].to_numpy(float)
    keep = np.ones(len(df), dtype=bool)
    for i, row in df.iterrows():
        if row["class_name"] != "punto_braille":
            continue
        dists = np.hypot(coords[:, 0] - row["cx"], coords[:, 1] - row["cy"])
        neighbors = np.sum((dists > 0.5) & (dists <= radius))
        if neighbors < 2:
            keep[i] = False
    return df[keep].reset_index(drop=True)


def remove_near_duplicates(df: pd.DataFrame, distance_px: float = 8.0) -> pd.DataFrame:
    if df.empty:
        return df
    ordered = df.sort_values("area", ascending=False).reset_index(drop=True)
    coords = ordered[["cx", "cy"]].to_numpy(float)
    taken = np.zeros(len(ordered), dtype=bool)
    kept = []

    for i in range(len(ordered)):
        if taken[i]:
            continue
        kept.append(i)
        dists = np.hypot(coords[:, 0] - coords[i, 0], coords[:, 1] - coords[i, 1])
        taken |= dists <= distance_px

    return ordered.iloc[kept].reset_index(drop=True)


def select_edge_points(df: pd.DataFrame, pct: float, outer_point_count: int):
    x_low = np.percentile(df["cx"], pct)
    x_high = np.percentile(df["cx"], 100 - pct)
    y_low = np.percentile(df["cy"], pct)
    y_high = np.percentile(df["cy"], 100 - pct)
    candidates = {
        "left": df[df["cx"] <= x_low].copy(),
        "right": df[df["cx"] >= x_high].copy(),
        "top": df[df["cy"] <= y_low].copy(),
        "bottom": df[df["cy"] >= y_high].copy(),
    }
    left_outer = candidates["left"].groupby(candidates["left"]["cy"].round().astype(int), as_index=False).agg({"cx": "min", "cy": "mean"})
    right_outer = candidates["right"].groupby(candidates["right"]["cy"].round().astype(int), as_index=False).agg({"cx": "max", "cy": "mean"})
    top_outer = candidates["top"].groupby(candidates["top"]["cx"].round().astype(int), as_index=False).agg({"cx": "mean", "cy": "min"})
    bottom_outer = candidates["bottom"].groupby(candidates["bottom"]["cx"].round().astype(int), as_index=False).agg({"cx": "mean", "cy": "max"})
    edges = {
        "left": left_outer.nsmallest(min(outer_point_count, len(left_outer)), "cx")[["cx", "cy"]].sort_values("cy").reset_index(drop=True),
        "right": right_outer.nlargest(min(outer_point_count, len(right_outer)), "cx")[["cx", "cy"]].sort_values("cy").reset_index(drop=True),
        "top": top_outer.nsmallest(min(outer_point_count, len(top_outer)), "cy")[["cx", "cy"]].sort_values("cx").reset_index(drop=True),
        "bottom": bottom_outer.nlargest(min(outer_point_count, len(bottom_outer)), "cy")[["cx", "cy"]].sort_values("cx").reset_index(drop=True),
    }
    return edges


def fit_constant_y(points: pd.DataFrame):
    y = points["cy"].to_numpy()
    base = LinearRegression()
    dummy_x = np.zeros((len(y), 1))
    residual_threshold = max(1.0, np.std(y) * RANSAC_RESIDUAL_SCALE)
    model = RANSACRegressor(base, min_samples=RANSAC_MIN_SAMPLES, residual_threshold=residual_threshold, random_state=42)
    model.fit(dummy_x, y)
    return 0.0, float(model.estimator_.intercept_), model.inlier_mask_


def fit_constant_x(points: pd.DataFrame):
    x = points["cx"].to_numpy()
    base = LinearRegression()
    dummy_y = np.zeros((len(x), 1))
    residual_threshold = max(1.0, np.std(x) * RANSAC_RESIDUAL_SCALE)
    model = RANSACRegressor(base, min_samples=RANSAC_MIN_SAMPLES, residual_threshold=residual_threshold, random_state=42)
    model.fit(dummy_y, x)
    return 0.0, float(model.estimator_.intercept_), model.inlier_mask_


def four_point_homography(src_pts, dst_pts):
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
        A.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
    A = np.asarray(A, dtype=float)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def apply_homography(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.c_[points[:, 0], points[:, 1], np.ones(len(points))]
    warped = (H @ pts.T).T
    return warped[:, :2] / warped[:, 2:3]


def estimate_dot_pitch(values: np.ndarray, min_step: float = 15.0, max_step: float = 35.0) -> float:
    """Estima la separación entre puntos adyacentes dentro de una celda."""
    vals = np.sort(np.unique(np.round(np.asarray(values, dtype=float), 1)))
    if len(vals) < 2:
        return 20.0
    diffs = np.diff(vals)
    diffs = diffs[(diffs >= min_step) & (diffs <= max_step)]
    if len(diffs) == 0:
        diffs = np.diff(vals)
        diffs = diffs[(diffs >= 10.0) & (diffs <= 50.0)]
    return float(np.median(diffs)) if len(diffs) else 20.0


def fit_axis_grid(coord_values: np.ndarray, step_hint: float, min_step: float, max_step: float):
    vals = np.asarray(coord_values, dtype=float)
    if len(vals) == 0:
        return step_hint, 0.0

    best_offset = 0.0
    best_score = np.inf
    n_steps = max(2, int(np.ceil((vals.max() - vals.min()) / step_hint)) + 2)
    n_steps = min(n_steps, 400)
    offsets = np.linspace(0.0, step_hint, min(120, max(20, int(step_hint * 1000) + 1)), endpoint=False)

    for off in offsets:
        grid = vals.min() - step_hint + off + np.arange(n_steps) * step_hint
        dist = np.abs(vals[:, None] - grid[None, :]).min(axis=1)
        score = float(np.mean(dist))
        if score < best_score:
            best_score = score
            best_offset = float(off)

    offset = float(vals.min() - step_hint + best_offset)
    return float(step_hint), offset


def cluster_axis_centers(values: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    labels = DBSCAN(eps=eps, min_samples=1).fit(arr).labels_
    centers = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        centers.append(float(np.median(arr[labels == lab, 0])))
    return np.array(sorted(centers), dtype=float)


def expand_grid_centers(centers: np.ndarray, pitch: float, min_v: float, max_v: float) -> np.ndarray:
    _, origin = fit_axis_grid(
        centers if len(centers) else np.array([min_v, max_v]),
        pitch,
        pitch * 0.5,
        pitch * 2.0,
    )
    start = origin - pitch * 2
    stop = max_v + pitch * 2
    count = int(np.ceil((stop - start) / pitch)) + 1
    return start + np.arange(count) * pitch


def nearest_axis_index(centers: np.ndarray, value: float, tol: float) -> int | None:
    if len(centers) == 0:
        return None
    idx = int(np.argmin(np.abs(centers - value)))
    return idx if abs(centers[idx] - value) <= tol else None


def estimate_page_grid(df: pd.DataFrame):
    """Estima rejilla en píxeles (las imágenes de entrada ya están rectificadas)."""
    edges = select_edge_points(df, EDGE_PERCENTILE, OUTER_POINT_COUNT)
    for name, pts in edges.items():
        if len(pts) < MIN_EDGE_POINTS:
            raise ValueError(f"Pocos puntos en borde '{name}': {len(pts)}")

    top_fit = fit_constant_y(edges["top"])
    bottom_fit = fit_constant_y(edges["bottom"])
    left_fit = fit_constant_x(edges["left"])
    right_fit = fit_constant_x(edges["right"])
    corners = {
        "top_left": (left_fit[1], top_fit[1]),
        "top_right": (right_fit[1], top_fit[1]),
        "bottom_left": (left_fit[1], bottom_fit[1]),
        "bottom_right": (right_fit[1], bottom_fit[1]),
    }

    x_pitch = estimate_dot_pitch(df["cx"].to_numpy())
    y_pitch = estimate_dot_pitch(df["cy"].to_numpy())
    col_seed = cluster_axis_centers(df["cx"].to_numpy(), eps=max(6.0, x_pitch * 0.45))
    row_seed = cluster_axis_centers(df["cy"].to_numpy(), eps=max(6.0, y_pitch * 0.45))
    col_centers = expand_grid_centers(col_seed, x_pitch, float(df["cx"].min()), float(df["cx"].max()))
    row_centers = expand_grid_centers(row_seed, y_pitch, float(df["cy"].min()), float(df["cy"].max()))
    return corners, x_pitch, y_pitch, col_centers, row_centers


def assign_grid(
    df: pd.DataFrame,
    x_pitch: float,
    col_centers: np.ndarray,
    y_pitch: float,
    row_centers: np.ndarray,
):
    out = df.copy()
    x_tol = max(8.0, x_pitch * 0.65)
    y_tol = max(8.0, y_pitch * 0.65)

    dot_cols = []
    dot_rows = []
    snap_x = []
    snap_y = []
    for cx, cy in zip(out["cx"].to_numpy(), out["cy"].to_numpy()):
        dc = nearest_axis_index(col_centers, cx, x_tol)
        dr = nearest_axis_index(row_centers, cy, y_tol)
        dot_cols.append(dc)
        dot_rows.append(dr)
        snap_x.append(col_centers[dc] if dc is not None else np.nan)
        snap_y.append(row_centers[dr] if dr is not None else np.nan)

    out["dot_col"] = dot_cols
    out["dot_row"] = dot_rows
    out["snap_x"] = snap_x
    out["snap_y"] = snap_y
    out = out.dropna(subset=["dot_col", "dot_row"]).copy()
    out["dot_col"] = out["dot_col"].astype(int)
    out["dot_row"] = out["dot_row"].astype(int)
    out["dot_id"] = 1 + (out["dot_col"] % 2) * 3 + (out["dot_row"] % 3)
    out["cell_col"] = out["dot_col"] // 2
    out["cell_row"] = out["dot_row"] // 3
    return out


def filter_grid_outliers(df: pd.DataFrame, x_pitch: float, y_pitch: float, tol_factor: float = 0.75) -> pd.DataFrame:
    if df.empty:
        return df
    err = np.hypot(df["cx"].to_numpy() - df["snap_x"].to_numpy(), df["cy"].to_numpy() - df["snap_y"].to_numpy())
    tol = tol_factor * min(x_pitch, y_pitch)
    return df[err <= tol].reset_index(drop=True)


def _pick_slot_rows(grp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    huecos = grp[grp["class_name"] == "hueco_braille"].sort_values("area", ascending=False)
    puntos = grp[grp["class_name"] == "punto_braille"].sort_values("area", ascending=False)
    if not huecos.empty:
        clean = huecos.iloc[[0]]
        removed_dup = huecos.iloc[1:]
        removed_fp = puntos
        return clean, removed_fp, removed_dup
    if not puntos.empty:
        return puntos.iloc[[0]], puntos.iloc[0:0], puntos.iloc[1:]
    return grp.iloc[0:0], grp.iloc[0:0], grp.iloc[0:0]


def resolve_conflicts(assigned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Elimina falsos positivos (punto donde hay hueco) y duplicados por celda."""
    if assigned.empty:
        empty = assigned.iloc[0:0].copy()
        return empty, empty, empty

    grouped = assigned.groupby(["cell_row", "cell_col", "dot_id"], sort=False)
    clean_parts = []
    fp_parts = []
    dup_parts = []
    for _, grp in grouped:
        clean, fp, dup = _pick_slot_rows(grp)
        clean_parts.append(clean)
        fp_parts.append(fp)
        dup_parts.append(dup)

    clean = pd.concat(clean_parts, ignore_index=True) if clean_parts else assigned.iloc[0:0].copy()
    removed_fp_df = pd.concat(fp_parts, ignore_index=True) if fp_parts else assigned.iloc[0:0].copy()
    removed_dup_df = pd.concat(dup_parts, ignore_index=True) if dup_parts else assigned.iloc[0:0].copy()
    return clean, removed_fp_df, removed_dup_df


def group_lines(df: pd.DataFrame, line_gap_cells: float = 2.5) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    cell_rows = np.sort(out["cell_row"].unique())
    if len(cell_rows) <= 1:
        out["line"] = 0
        return out

    diffs = np.diff(cell_rows)
    gap = max(np.median(diffs[diffs > 0]) * line_gap_cells, 1.5)
    line_ids = [0]
    for i in range(1, len(cell_rows)):
        if cell_rows[i] - cell_rows[i - 1] > gap:
            line_ids.append(line_ids[-1] + 1)
        else:
            line_ids.append(line_ids[-1])
    row_to_line = {r: l for r, l in zip(cell_rows, line_ids)}
    out["line"] = out["cell_row"].map(row_to_line)
    return out


def build_cells(clean: pd.DataFrame) -> pd.DataFrame:
    if clean.empty:
        return pd.DataFrame(columns=list(BrailleCell.__dataclass_fields__.keys()))

    clean = group_lines(clean)
    cells = []
    for (line, cell_row, cell_col), grp in clean.groupby(["line", "cell_row", "cell_col"]):
        puntos = grp[grp["class_name"] == "punto_braille"]
        huecos = grp[grp["class_name"] == "hueco_braille"]
        raised = tuple(sorted(int(v) for v in puntos["dot_id"].unique()))
        char = BRAILLE_MAP_ES.get(raised, "?")
        if raised == (6,):
            continue
        if char == "?" and len(raised) == 0 and len(huecos) < 2:
            continue
        if char == "?" and len(raised) == 1 and len(puntos) == 1 and len(huecos) == 0:
            continue
        cells.append(
            BrailleCell(
                line=int(line),
                cell_row=int(cell_row),
                cell_col=int(cell_col),
                center_x=float(grp["cx"].mean()),
                center_y=float(grp["cy"].mean()),
                raised_dots=raised,
                char=char,
                n_puntos=int(len(puntos)),
                n_huecos=int(len(huecos)),
            )
        )
    return pd.DataFrame([asdict(c) for c in cells])


def apply_number_mode(text: str) -> str:
    out = []
    in_number = False
    number_map = {"a": "1", "b": "2", "c": "3", "d": "4", "e": "5", "f": "6", "g": "7", "h": "8", "i": "9", "j": "0"}
    for ch in text:
        if ch == "num":
            in_number = True
            continue
        if in_number and ch in number_map:
            out.append(number_map[ch])
            continue
        if in_number and ch not in number_map and ch != " ":
            in_number = False
        if ch == "may":
            if out:
                out[-1] = out[-1].upper()
            continue
        if ch != "num":
            out.append(ch)
    return "".join(out)


def reconstruct_text(cells_df: pd.DataFrame, word_gap_cells: float = 1.8) -> str:
    if cells_df.empty:
        return ""

    usable = cells_df[cells_df["char"] != "?"].copy()
    if usable.empty:
        return ""

    lines_out = []
    for line_id in sorted(usable["line"].unique()):
        line = usable[usable["line"] == line_id].sort_values("cell_col").reset_index(drop=True)
        parts = []
        prev_col = None
        for _, row in line.iterrows():
            if prev_col is not None:
                gap = row["cell_col"] - prev_col
                if gap > 1:
                    parts.append(" " * max(1, int(round((gap - 1) / word_gap_cells))))
            parts.append(row["char"])
            prev_col = row["cell_col"]
        lines_out.append("".join(parts).rstrip())
    text = "\n".join(line for line in lines_out if line)
    return apply_number_mode(text)


def postprocess_predictions(df: pd.DataFrame) -> dict:
    raw_n = len(df)
    df = filter_by_area(df, min_area=min(MIN_AREA_PUNTO, MIN_AREA_HUECO))
    df = remove_near_duplicates(df, distance_px=6.0)

    puntos_n = int((df["class_name"] == "punto_braille").sum())
    huecos_n = int((df["class_name"] == "hueco_braille").sum())

    corners, x_pitch, y_pitch, col_centers, row_centers = estimate_page_grid(df)
    df = filter_unsupported_puntos(df, x_pitch, y_pitch)
    assigned = assign_grid(df, x_pitch, col_centers, y_pitch, row_centers)
    assigned = filter_grid_outliers(assigned, x_pitch, y_pitch)
    clean, removed_fp, removed_dup = resolve_conflicts(assigned)
    cells_df = build_cells(clean)
    text = reconstruct_text(cells_df)

    return {
        "raw_n": raw_n,
        "filtered_n": len(df),
        "assigned_n": len(assigned),
        "clean_n": len(clean),
        "removed_fp_n": len(removed_fp),
        "removed_dup_n": len(removed_dup),
        "n_cells": len(cells_df),
        "corners": corners,
        "grid": {
            "x_pitch": x_pitch,
            "y_pitch": y_pitch,
            "n_col_centers": int(len(col_centers)),
            "n_row_centers": int(len(row_centers)),
        },
        "assigned": assigned,
        "clean": clean,
        "removed_fp": removed_fp,
        "removed_dup": removed_dup,
        "cells_df": cells_df,
        "text": text,
        "puntos_n": puntos_n,
        "huecos_n": huecos_n,
    }


def save_outputs(result: dict, out_dir: Path, csv_stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    result["clean"].to_csv(out_dir / "points_clean.csv", index=False)
    result["removed_fp"].to_csv(out_dir / "points_removed_false_positive.csv", index=False)
    result["removed_dup"].to_csv(out_dir / "points_removed_duplicate.csv", index=False)
    result["cells_df"].to_csv(out_dir / "braille_cells.csv", index=False)

    with open(out_dir / "transcription.txt", "w", encoding="utf-8") as f:
        f.write(result["text"])

    report = {
        "source_csv": csv_stem,
        "raw_detections": result["raw_n"],
        "after_area_and_dedup": result["filtered_n"],
        "assigned_to_grid": result["assigned_n"],
        "after_conflict_resolution": result["clean_n"],
        "removed_false_positives": result["removed_fp_n"],
        "removed_duplicates": result["removed_dup_n"],
        "braille_cells": result["n_cells"],
        "puntos_input": result["puntos_n"],
        "huecos_input": result["huecos_n"],
        "corners": {k: {"x": v[0], "y": v[1]} for k, v in result["corners"].items()},
        "grid": result["grid"],
        "transcription": result["text"],
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _save_diagnostic_plot(result, out_dir / "transcription_plot.png")


def _save_diagnostic_plot(result: dict, out_png: Path):
    clean = result["clean"]
    cells = result["cells_df"]
    if clean.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 10))
    puntos = clean[clean["class_name"] == "punto_braille"]
    huecos = clean[clean["class_name"] == "hueco_braille"]
    if not puntos.empty:
        ax.scatter(puntos["cx"], puntos["cy"], s=18, c="tab:green", label="punto_braille", alpha=0.8)
    if not huecos.empty:
        ax.scatter(huecos["cx"], huecos["cy"], s=14, c="tab:orange", marker="x", label="hueco_braille", alpha=0.7)
    if not cells.empty and len(cells) <= 400:
        for _, row in cells.iterrows():
            ax.annotate(
                row["char"] if row["char"] != " " else "·",
                (row["center_x"], row["center_y"]),
                fontsize=7,
                ha="center",
                va="center",
                color="white",
                bbox={"boxstyle": "round,pad=0.15", "fc": "black", "alpha": 0.6},
            )
    ax.set_title("Transcripción Braille (post-procesado)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Post-procesa CSV de puntos y transcribe braille español.")
    parser.add_argument("csv_path", type=str, help="CSV generado por 08_predict.py")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Carpeta de salida (por defecto: output/<nombre_csv>)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path).resolve()
    csv_stem = csv_path.stem
    out_dir = Path(args.out_dir).resolve() if args.out_dir else csv_path.parent.parent / "output" / csv_stem

    df = load_predictions(csv_path)
    result = postprocess_predictions(df)
    save_outputs(result, out_dir, csv_stem)

    print(f"Entrada: {len(df)} detecciones ({result['puntos_n']} puntos, {result['huecos_n']} huecos)")
    print(f"Post-procesado: {result['clean_n']} puntos limpios | {result['removed_fp_n']} FP | {result['removed_dup_n']} duplicados")
    print(f"Celdas braille: {result['n_cells']}")
    print(f"Salida: {out_dir}")
    print("--- Transcripción ---")
    print(result["text"])


if __name__ == "__main__":
    main()
