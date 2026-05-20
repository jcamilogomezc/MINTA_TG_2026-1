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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()]
    )
    return log_path



def load_points(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"cx", "cy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df[["cx", "cy"]].dropna().copy()
    return df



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


    left_outer = (
        candidates["left"]
        .groupby(candidates["left"]["cy"].round().astype(int), as_index=False)
        .agg({"cx": "min", "cy": "mean"})
    )


    right_outer = (
        candidates["right"]
        .groupby(candidates["right"]["cy"].round().astype(int), as_index=False)
        .agg({"cx": "max", "cy": "mean"})
    )


    top_outer = (
        candidates["top"]
        .groupby(candidates["top"]["cx"].round().astype(int), as_index=False)
        .agg({"cx": "mean", "cy": "min"})
    )


    bottom_outer = (
        candidates["bottom"]
        .groupby(candidates["bottom"]["cx"].round().astype(int), as_index=False)
        .agg({"cx": "mean", "cy": "max"})
    )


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


    thresholds = {
        "x_low": float(x_low),
        "x_high": float(x_high),
        "y_low": float(y_low),
        "y_high": float(y_high),
        "outer_point_count": int(outer_point_count),
    }


    return edges, thresholds



def fit_constant_y(points: pd.DataFrame, use_ransac=True):
    """
    Forces a perfectly horizontal line (y = constant) by extracting the optimal median/mean 
    of the points, preserving RANSAC's ability to reject vertical outliers.
    """
    y = points["cy"].to_numpy()

    if len(points) < 2:
        raise ValueError("Not enough points to fit line")

    if use_ransac:
        base = LinearRegression()
        # A dummy zero-array forces LinearRegression to only fit the intercept (constant value)
        dummy_x = np.zeros((len(y), 1))
        residual_threshold = max(1.0, np.std(y) * RANSAC_RESIDUAL_SCALE)
        model = RANSACRegressor(
            base,
            min_samples=RANSAC_MIN_SAMPLES,
            residual_threshold=residual_threshold,
            random_state=42,
        )
        model.fit(dummy_x, y)
        inliers = model.inlier_mask_
        b = float(model.estimator_.intercept_)
        return 0.0, b, inliers

    # Fallback if no RANSAC
    return 0.0, float(np.median(y)), np.ones_like(y, dtype=bool)



def fit_constant_x(points: pd.DataFrame, use_ransac=True):
    """
    Forces a perfectly vertical line (x = constant) by extracting the optimal median/mean 
    of the points, preserving RANSAC's ability to reject horizontal outliers.
    """
    x = points["cx"].to_numpy()

    if len(points) < 2:
        raise ValueError("Not enough points to fit line")

    if use_ransac:
        base = LinearRegression()
        # A dummy zero-array forces LinearRegression to only fit the intercept (constant value)
        dummy_y = np.zeros((len(x), 1))
        residual_threshold = max(1.0, np.std(x) * RANSAC_RESIDUAL_SCALE)
        model = RANSACRegressor(
            base,
            min_samples=RANSAC_MIN_SAMPLES,
            residual_threshold=residual_threshold,
            random_state=42,
        )
        model.fit(dummy_y, x)
        inliers = model.inlier_mask_
        c = float(model.estimator_.intercept_)
        return 0.0, c, inliers

    # Fallback if no RANSAC
    return 0.0, float(np.median(x)), np.ones_like(x, dtype=bool)



def intersect_orthogonal(b, c):
    """
    Trivially combines the y-intercept of the horizontal line and the x-intercept 
    of the vertical line into an intersecting (x, y) coordinate.
    """
    return float(c), float(b)



def line_segment_for_y_line(m, b, x_min, x_max, num=200):
    xs = np.linspace(x_min, x_max, num)
    ys = m * xs + b
    return xs, ys



def line_segment_for_x_line(a, c, y_min, y_max, num=200):
    ys = np.linspace(y_min, y_max, num)
    xs = a * ys + c
    return xs, ys



def save_results(output_dir, corners, thresholds, top_fit, bottom_fit, left_fit, right_fit):
    rows = []
    for name, (x, y) in corners.items():
        rows.append({"corner": name, "x": x, "y": y})
    pd.DataFrame(rows).to_csv(output_dir / "corners.csv", index=False)


    payload = {
        "csv_name": CSV_NAME,
        "thresholds": thresholds,
        "fits": {
            "top": {"m": top_fit[0], "b": top_fit[1]},
            "bottom": {"m": bottom_fit[0], "b": bottom_fit[1]},
            "left": {"a": left_fit[0], "c": left_fit[1]},
            "right": {"a": right_fit[0], "c": right_fit[1]},
        },
        "corners": {k: {"x": v[0], "y": v[1]} for k, v in corners.items()},
    }


    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)



def make_plot(df, edges, top_fit, bottom_fit, left_fit, right_fit, corners, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(df["cx"], df["cy"], s=8, c="lightgray", alpha=0.6, label="All points")


    colors = {
        "top": "tab:blue",
        "bottom": "tab:orange",
        "left": "tab:green",
        "right": "tab:red",
    }


    for name, pts in edges.items():
        ax.scatter(pts["cx"], pts["cy"], s=14, alpha=0.9, c=colors[name], label=f"{name.title()} outer points")


    x_min, x_max = df["cx"].min(), df["cx"].max()
    y_min, y_max = df["cy"].min(), df["cy"].max()


    xs, ys = line_segment_for_y_line(top_fit[0], top_fit[1], x_min, x_max)
    ax.plot(xs, ys, c=colors["top"], lw=2.5, label="Top line")


    xs, ys = line_segment_for_y_line(bottom_fit[0], bottom_fit[1], x_min, x_max)
    ax.plot(xs, ys, c=colors["bottom"], lw=2.5, label="Bottom line")


    xs, ys = line_segment_for_x_line(left_fit[0], left_fit[1], y_min, y_max)
    ax.plot(xs, ys, c=colors["left"], lw=2.5, label="Left line")


    xs, ys = line_segment_for_x_line(right_fit[0], right_fit[1], y_min, y_max)
    ax.plot(xs, ys, c=colors["right"], lw=2.5, label="Right line")


    for name, (x, y) in corners.items():
        ax.scatter([x], [y], s=80, c="black", marker="x")
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, 8), fontsize=9)


    ax.set_title(f"Detected orthogonal corners for {CSV_NAME}")
    ax.set_xlabel("cx")
    ax.set_ylabel("cy")


    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=8,
        frameon=True
    )


    ax.grid(alpha=0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    fig.tight_layout(rect=[0, 0, 0.8, 1])
    fig.savefig(output_dir / "corner_detection_plot.png", dpi=200)
    plt.close(fig)



def main():
    _, csv_path, output_dir, _ = setup_paths()
    log_path = setup_logging(output_dir)


    logging.info("Reading CSV from %s", csv_path)
    df = load_points(csv_path)
    logging.info("Loaded %d points", len(df))


    edges, thresholds = select_edge_points(df, EDGE_PERCENTILE, OUTER_POINT_COUNT)


    for name, pts in edges.items():
        if len(pts) < MIN_EDGE_POINTS:
            raise ValueError(f"Edge '{name}' has too few candidate points after outer-point filtering: {len(pts)}")
        logging.info("%s edge outer points: %d", name, len(pts))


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


    save_results(output_dir, corners, thresholds, top_fit, bottom_fit, left_fit, right_fit)
    make_plot(df, edges, top_fit, bottom_fit, left_fit, right_fit, corners, output_dir)


    print("Detected orthogonal corners:")
    for name, (x, y) in corners.items():
        print(f"- {name}: ({x:.3f}, {y:.3f})")


    print(f"Results saved in: {output_dir}")
    print(f"Log file: {log_path}")



if __name__ == "__main__":
    main()