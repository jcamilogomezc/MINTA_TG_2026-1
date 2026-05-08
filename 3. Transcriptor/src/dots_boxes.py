#!/usr/bin/env python3
from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor

CSV_NAME = "IMG_0594_final_points.csv"
INPUT_DIRNAME = "dots"
OUTPUT_DIRNAME = "output"
EDGE_PERCENTILE = 8.0
OUTER_POINT_COUNT = 40
MIN_EDGE_POINTS = 30
USE_RANSAC = True
RANSAC_MIN_SAMPLES = 0.5
RANSAC_RESIDUAL_SCALE = 2.0
BRAILLE_DOTS = {
    1: (0, 0), 2: (0, 1), 3: (0, 2),
    4: (1, 0), 5: (1, 1), 6: (1, 2),
}

def setup_paths():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    input_csv = project_root / INPUT_DIRNAME / CSV_NAME
    csv_stem = Path(CSV_NAME).stem
    output_dir = project_root / OUTPUT_DIRNAME / csv_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    return project_root, input_csv, output_dir, csv_stem

def setup_logging(output_dir: Path):
    log_path = output_dir / "run.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()])
    return log_path

def load_points(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"cx", "cy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df[["cx", "cy"]].dropna().copy()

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
    left_outer = left_outer.nsmallest(min(outer_point_count, len(left_outer)), "cx")
    right_outer = right_outer.nlargest(min(outer_point_count, len(right_outer)), "cx")
    top_outer = top_outer.nsmallest(min(outer_point_count, len(top_outer)), "cy")
    bottom_outer = bottom_outer.nlargest(min(outer_point_count, len(bottom_outer)), "cy")
    edges = {
        "left": left_outer[["cx", "cy"]].sort_values("cy").reset_index(drop=True),
        "right": right_outer[["cx", "cy"]].sort_values("cy").reset_index(drop=True),
        "top": top_outer[["cx", "cy"]].sort_values("cx").reset_index(drop=True),
        "bottom": bottom_outer[["cx", "cy"]].sort_values("cx").reset_index(drop=True),
    }
    thresholds = {"x_low": float(x_low), "x_high": float(x_high), "y_low": float(y_low), "y_high": float(y_high), "outer_point_count": int(outer_point_count)}
    return edges, thresholds

def fit_constant_y(points: pd.DataFrame, use_ransac=True):
    y = points["cy"].to_numpy()
    if len(points) < 2:
        raise ValueError("Not enough points to fit line")
    if use_ransac:
        base = LinearRegression()
        dummy_x = np.zeros((len(y), 1))
        residual_threshold = max(1.0, np.std(y) * RANSAC_RESIDUAL_SCALE)
        model = RANSACRegressor(base, min_samples=RANSAC_MIN_SAMPLES, residual_threshold=residual_threshold, random_state=42)
        model.fit(dummy_x, y)
        return 0.0, float(model.estimator_.intercept_), model.inlier_mask_
    return 0.0, float(np.median(y)), np.ones_like(y, dtype=bool)

def fit_constant_x(points: pd.DataFrame, use_ransac=True):
    x = points["cx"].to_numpy()
    if len(points) < 2:
        raise ValueError("Not enough points to fit line")
    if use_ransac:
        base = LinearRegression()
        dummy_y = np.zeros((len(x), 1))
        residual_threshold = max(1.0, np.std(x) * RANSAC_RESIDUAL_SCALE)
        model = RANSACRegressor(base, min_samples=RANSAC_MIN_SAMPLES, residual_threshold=residual_threshold, random_state=42)
        model.fit(dummy_y, x)
        return 0.0, float(model.estimator_.intercept_), model.inlier_mask_
    return 0.0, float(np.median(x)), np.ones_like(x, dtype=bool)

def intersect_orthogonal(b, c):
    return float(c), float(b)

def line_segment_for_y_line(m, b, x_min, x_max, num=200):
    xs = np.linspace(x_min, x_max, num)
    ys = m * xs + b
    return xs, ys

def line_segment_for_x_line(a, c, y_min, y_max, num=200):
    ys = np.linspace(y_min, y_max, num)
    xs = a * ys + c
    return xs, ys

def four_point_homography(src_pts, dst_pts):
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
        A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])
    A = np.asarray(A, dtype=float)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]

def apply_homography(points, H):
    pts = np.c_[points[:, 0], points[:, 1], np.ones(len(points))]
    warped = (H @ pts.T).T
    warped = warped[:, :2] / warped[:, 2:3]
    return warped

def project_to_page(df, corners):
    src = np.array([corners["top_left"], corners["top_right"], corners["bottom_right"], corners["bottom_left"]], dtype=float)
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    H = four_point_homography(src, dst)
    invH = np.linalg.inv(H)
    warped = apply_homography(df[["cx", "cy"]].to_numpy(), H)
    return warped, H, invH

def estimate_steps_1d(values, robust=True):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) < 2:
        return 1.0, np.array([1.0])
    diffs = np.diff(values)
    diffs = diffs[np.isfinite(diffs) & (diffs > 1e-6)]
    if len(diffs) == 0:
        return 1.0, np.array([1.0])
    q1, q3 = np.percentile(diffs, [25, 75])
    iqr = max(q3 - q1, 1e-6)
    filtered = diffs[(diffs >= q1 - 1.5 * iqr) & (diffs <= q3 + 1.5 * iqr)]
    data = filtered if len(filtered) else diffs
    rounded = np.round(data / max(np.median(data), 1e-6), 1)
    uniq, cnt = np.unique(np.round(data, 2), return_counts=True)
    step = float(uniq[np.argmax(cnt)]) if len(uniq) else float(np.median(data))
    return max(step, 1e-6), data

def fit_axis_grid(coord_values, step_hint=None):
    vals = np.sort(np.asarray(coord_values, dtype=float))
    if len(vals) == 0:
        return 1.0, 0.0
    if step_hint is None:
        step_hint, _ = estimate_steps_1d(vals)
    spans = np.arange(0, max(2, int(np.ceil((vals.max() - vals.min()) / step_hint)) + 3))
    best = None
    for off in np.linspace(0, step_hint, 400, endpoint=False):
        dist = np.min(np.abs(vals[:, None] - (vals.min() - step_hint + off + spans * step_hint)[None, :]), axis=1)
        score = float(np.mean(dist))
        if best is None or score < best[0]:
            best = (score, off)
    offset = float(vals.min() - step_hint + best[1])
    return float(step_hint), offset

def assign_braille_points(df, warped, x_step, x_off, y_step, y_off):
    x_idx = np.floor((warped[:, 0] - x_off) / x_step).astype(int)
    y_idx = np.floor((warped[:, 1] - y_off) / y_step).astype(int)
    cell_x = x_off + x_idx * x_step
    cell_y = y_off + y_idx * y_step
    local_x = (warped[:, 0] - cell_x) / x_step
    local_y = (warped[:, 1] - cell_y) / y_step
    order = np.array([0, 3, 1, 4, 2, 5])
    row = np.clip(np.round(local_y * 2).astype(int), 0, 2)
    col = np.clip(np.round(local_x * 2).astype(int), 0, 1)
    local_id = np.array([1 + (c * 3 + r) for r, c in zip(row, col)])
    out = df.copy()
    out["x_warped"] = warped[:, 0]
    out["y_warped"] = warped[:, 1]
    out["fila_global"] = y_idx
    out["columna_global"] = x_idx
    out["punto_interno_id"] = local_id
    return out

def build_grid_records(warped_df, x_step, x_off, y_step, y_off):
    xmin, xmax = warped_df["x_warped"].min(), warped_df["x_warped"].max()
    ymin, ymax = warped_df["y_warped"].min(), warped_df["y_warped"].max()
    gx = np.arange(np.floor((xmin - x_off) / x_step) - 1, np.ceil((xmax - x_off) / x_step) + 2).astype(int)
    gy = np.arange(np.floor((ymin - y_off) / y_step) - 1, np.ceil((ymax - y_off) / y_step) + 2).astype(int)
    return gx, gy

def save_results(output_dir, corners, thresholds, top_fit, bottom_fit, left_fit, right_fit, df_assigned):
    pd.DataFrame([{"corner": name, "x": x, "y": y} for name, (x, y) in corners.items()]).to_csv(output_dir / "corners.csv", index=False)
    df_assigned[["fila_global", "columna_global", "punto_interno_id", "cx", "cy"]].rename(columns={"cx":"x_original","cy":"y_original"}).to_csv(output_dir / "braille_points.csv", index=False)
    payload = {"thresholds": thresholds, "fits": {"top": {"m": top_fit[0], "b": top_fit[1]}, "bottom": {"m": bottom_fit[0], "b": bottom_fit[1]}, "left": {"a": left_fit[0], "c": left_fit[1]}, "right": {"a": right_fit[0], "c": right_fit[1]}}, "corners": {k: {"x": v[0], "y": v[1]} for k, v in corners.items()}}
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(output_dir / "braille_points.json", "w", encoding="utf-8") as f:
        json.dump(df_assigned[["fila_global", "columna_global", "punto_interno_id", "cx", "cy"]].rename(columns={"cx":"x_original","cy":"y_original"}).to_dict(orient="records"), f, ensure_ascii=False, indent=2)

def make_plot(df, warped, x_step, x_off, y_step, y_off, corners, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(warped[:, 0], warped[:, 1], s=10, c="black", alpha=0.75, label="Puntos rectificados")
    xmin, xmax = warped[:, 0].min(), warped[:, 0].max()
    ymin, ymax = warped[:, 1].min(), warped[:, 1].max()
    xs = np.arange(np.floor((xmin - x_off) / x_step) - 1, np.ceil((xmax - x_off) / x_step) + 2) * x_step + x_off
    ys = np.arange(np.floor((ymin - y_off) / y_step) - 1, np.ceil((ymax - y_off) / y_step) + 2) * y_step + y_off
    for x in xs:
        ax.axvline(x, color="red", lw=1, alpha=0.7)
    for y in ys:
        ax.axhline(y, color="red", lw=1, alpha=0.7)
    for name, (x, y) in corners.items():
        ax.scatter([x], [y], s=90, c="blue", marker="x")
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_title("Rejilla Braille uniforme con homografía")
    ax.set_xlabel("x rectificado")
    ax.set_ylabel("y rectificado")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output_dir / "braille_grid_plot.png", dpi=200)
    plt.close(fig)

def main():
    _, csv_path, output_dir, _ = setup_paths()
    setup_logging(output_dir)
    df = load_points(csv_path)
    edges, thresholds = select_edge_points(df, EDGE_PERCENTILE, OUTER_POINT_COUNT)
    for name, pts in edges.items():
        if len(pts) < MIN_EDGE_POINTS:
            raise ValueError(f"Edge '{name}' has too few candidate points after outer-point filtering: {len(pts)}")
    top_fit = fit_constant_y(edges["top"], use_ransac=USE_RANSAC)
    bottom_fit = fit_constant_y(edges["bottom"], use_ransac=USE_RANSAC)
    left_fit = fit_constant_x(edges["left"], use_ransac=USE_RANSAC)
    right_fit = fit_constant_x(edges["right"], use_ransac=USE_RANSAC)
    corners = {
        "top_left": intersect_orthogonal(top_fit[1], left_fit[1]),
        "top_right": intersect_orthogonal(top_fit[1], right_fit[1]),
        "bottom_left": intersect_orthogonal(bottom_fit[1], left_fit[1]),
        "bottom_right": intersect_orthogonal(bottom_fit[1], right_fit[1]),
    }
    warped, H, invH = project_to_page(df, corners)
    x_step, _ = estimate_steps_1d(np.sort(warped[:, 0]))
    y_step, _ = estimate_steps_1d(np.sort(warped[:, 1]))
    x_step, x_off = fit_axis_grid(warped[:, 0], x_step)
    y_step, y_off = fit_axis_grid(warped[:, 1], y_step)
    assigned = assign_braille_points(df, warped, x_step, x_off, y_step, y_off)
    gx, gy = build_grid_records(assigned, x_step, x_off, y_step, y_off)
    save_results(output_dir, corners, thresholds, top_fit, bottom_fit, left_fit, right_fit, assigned)
    assigned.to_csv(output_dir / "braille_points_detailed.csv", index=False)
    pd.DataFrame({"grid_x": np.repeat(gx, len(gy)), "grid_y": np.tile(gy, len(gx))}).to_csv(output_dir / "grid_cells.csv", index=False)
    with open(output_dir / "homography.json", "w", encoding="utf-8") as f:
        json.dump({"H": H.tolist(), "invH": invH.tolist(), "x_step": x_step, "y_step": y_step, "x_offset": x_off, "y_offset": y_off}, f, indent=2)
    make_plot(df, warped, x_step, x_off, y_step, y_off, corners, output_dir)
    print("Detected orthogonal corners:")
    for name, (x, y) in corners.items():
        print(f"- {name}: ({x:.3f}, {y:.3f})")
    print(f"Results saved in: {output_dir}")

if __name__ == "__main__":
    main()