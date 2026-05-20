#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

BRAILLE_MAP_ES = {
    (1,): 'a', (1,2): 'b', (1,4): 'c', (1,4,5): 'd', (1,5): 'e',
    (1,2,4): 'f', (1,2,4,5): 'g', (1,2,5): 'h', (2,4): 'i', (2,4,5): 'j',
    (1,3): 'k', (1,2,3): 'l', (1,3,4): 'm', (1,3,4,5): 'n', (1,3,5): 'o',
    (1,2,3,4): 'p', (1,2,3,4,5): 'q', (1,2,3,5): 'r', (2,3,4): 's', (2,3,4,5): 't',
    (1,3,6): 'u', (1,2,3,6): 'v', (2,4,5,6): 'w', (1,3,4,6): 'x', (1,3,4,5,6): 'y',
    (1,3,5,6): 'z', (1,2,3,5,6): 'á', (2,3,4,6): 'é', (3,4): 'í', (1,3,5): 'ó', (1,3,6): 'ú',
    (): ' '
}

@dataclass
class BrailleCell:
    row: int
    col: int
    center_x: float
    center_y: float
    dots: tuple
    char: str
    n_points: int


def robust_filter(df, area_q=(0.05, 0.98)):
    df = df.copy()
    lo, hi = df['area'].quantile(list(area_q))
    return df[(df['area'] >= lo) & (df['area'] <= hi)].reset_index(drop=True)


def estimate_rotation(points):
    xy = points[['cx', 'cy']].to_numpy(float)
    xy = xy - xy.mean(axis=0)
    cov = np.cov(xy.T)
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, np.argmax(vals)]
    angle = np.arctan2(v[1], v[0])
    if angle > np.pi/2:
        angle -= np.pi
    if angle < -np.pi/2:
        angle += np.pi
    if abs(angle) > np.deg2rad(45):
        angle += -np.sign(angle) * np.pi/2
    return angle


def rotate(points, angle):
    xy = points[['cx', 'cy']].to_numpy(float)
    center = xy.mean(axis=0)
    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s],[s, c]])
    rot = (xy - center) @ R.T + center
    out = points.copy()
    out['rx'] = rot[:,0]
    out['ry'] = rot[:,1]
    return out, center


def estimate_pitch(values):
    vals = np.sort(np.unique(np.round(values, 1)))
    diffs = np.diff(vals)
    diffs = diffs[(diffs > 8) & (diffs < 120)]
    if len(diffs) == 0:
        return None
    hist, edges = np.histogram(diffs, bins=min(30, max(5, len(diffs)//5)))
    idx = np.argmax(hist)
    return float((edges[idx] + edges[idx+1]) / 2)


def cluster_axis(values, eps, min_samples=1):
    arr = np.asarray(values).reshape(-1,1)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(arr).labels_
    clusters = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        mask = labels == lab
        clusters.append((np.median(arr[mask,0]), np.where(mask)[0]))
    clusters.sort(key=lambda t: t[0])
    centers = np.array([c for c,_ in clusters])
    groups = [idx for _, idx in clusters]
    return centers, groups


def nearest_index(centers, value, tol):
    if len(centers) == 0:
        return None
    j = int(np.argmin(np.abs(centers - value)))
    return j if abs(centers[j] - value) <= tol else None


def build_cells(df):
    y_pitch = estimate_pitch(df['ry']) or 26.0
    x_pitch = estimate_pitch(df['rx']) or 38.0
    row_centers, _ = cluster_axis(df['ry'], eps=max(6, y_pitch*0.35))
    col_centers, _ = cluster_axis(df['rx'], eps=max(6, x_pitch*0.35))
    row_step = np.median(np.diff(row_centers)) if len(row_centers) > 1 else y_pitch
    col_step = np.median(np.diff(col_centers)) if len(col_centers) > 1 else x_pitch

    dot_rows = {i: c for i, c in enumerate(row_centers)}
    dot_cols = {i: c for i, c in enumerate(col_centers)}

    df = df.copy()
    df['dot_r'] = [nearest_index(row_centers, y, tol=max(6, row_step*0.45)) for y in df['ry']]
    df['dot_c'] = [nearest_index(col_centers, x, tol=max(6, col_step*0.45)) for x in df['rx']]
    df = df.dropna(subset=['dot_r', 'dot_c']).copy()
    df['dot_r'] = df['dot_r'].astype(int)
    df['dot_c'] = df['dot_c'].astype(int)

    line_gap = row_step * 1.7
    line_ids = []
    cur = 0
    prev = row_centers[0] if len(row_centers) else 0
    line_start = [0]
    for i, y in enumerate(row_centers):
        if i == 0:
            line_ids.append(cur)
            continue
        if y - prev > line_gap:
            cur += 1
            line_start.append(i)
        line_ids.append(cur)
        prev = y
    row_to_line = {r: line_ids[r] for r in range(len(row_centers))}
    df['line'] = df['dot_r'].map(row_to_line)

    cells = []
    for line in sorted(df['line'].unique()):
        line_rows = [r for r,l in row_to_line.items() if l == line]
        local_rows = sorted(line_rows)
        row_rank = {r:i for i,r in enumerate(local_rows)}
        dfl = df[df['line']==line].copy()
        dfl['local_r'] = dfl['dot_r'].map(row_rank)
        dfl['cell_r'] = dfl['local_r'] // 3
        dfl['pos_r'] = (dfl['local_r'] % 3) + 1
        dfl['cell_c'] = dfl['dot_c'] // 2
        dfl['pos_c'] = (dfl['dot_c'] % 2) + 1
        dfl['dot_pos'] = dfl.apply(lambda z: z['pos_r'] if z['pos_c']==1 else z['pos_r']+3, axis=1)
        for (cr, cc), grp in dfl.groupby(['cell_r','cell_c']):
            dots = tuple(sorted(set(int(v) for v in grp['dot_pos'])))
            char = BRAILLE_MAP_ES.get(dots, ' ')
            cells.append(BrailleCell(
                row=int(line*10 + cr),
                col=int(cc),
                center_x=float(grp['rx'].mean()),
                center_y=float(grp['ry'].mean()),
                dots=dots,
                char=char,
                n_points=len(grp)
            ))
    cells_df = pd.DataFrame([c.__dict__ for c in cells])
    return df, cells_df, row_centers, col_centers


def reconstruct_text(cells_df, gap_factor=1.8):
    if cells_df.empty:
        return ''
    lines_out = []
    for row_id in sorted(cells_df['row'].unique()):
        line = cells_df[cells_df['row']==row_id].sort_values('col').reset_index(drop=True)
        if len(line) > 1:
            dx = np.diff(line['center_x'])
            base = np.median(dx)
        else:
            base = 1
        s = ''
        prev_col = None
        for _, r in line.iterrows():
            if prev_col is not None:
                gap = r['col'] - prev_col
                if gap > 1:
                    s += ' ' * max(1, int(round((gap-1)/gap_factor)))
            s += r['char']
            prev_col = r['col']
        lines_out.append(s.rstrip())
    return '\n'.join(lines_out)


def diagnostic_plot(df, row_centers, col_centers, cells_df, out_png):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(df['rx'], df['ry'], s=8, c='tab:green', alpha=0.7)
    for y in row_centers:
        ax.axhline(y, color='tab:blue', lw=0.4, alpha=0.3)
    for x in col_centers:
        ax.axvline(x, color='tab:red', lw=0.4, alpha=0.15)
    if not cells_df.empty:
        ax.scatter(cells_df['center_x'], cells_df['center_y'], s=18, c='black', marker='x')
    ax.invert_yaxis()
    ax.set_title('Braille grid diagnostics')
    ax.set_xlabel('x corregido')
    ax.set_ylabel('y corregido')
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv_path', type=str)
    ap.add_argument('--out-dir', type=str, default='output')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    df = robust_filter(df)
    angle = estimate_rotation(df)
    rot_df, center = rotate(df, angle)
    rot_df, cells_df, row_centers, col_centers = build_cells(rot_df)
    text = reconstruct_text(cells_df)

    corners = {
        'top_left': (float(rot_df['rx'].min()), float(rot_df['ry'].min())),
        'top_right': (float(rot_df['rx'].max()), float(rot_df['ry'].min())),
        'bottom_left': (float(rot_df['rx'].min()), float(rot_df['ry'].max())),
        'bottom_right': (float(rot_df['rx'].max()), float(rot_df['ry'].max())),
    }

    cells_df.to_csv(out_dir / 'braille_cells_detected.csv', index=False)
    with open(out_dir / 'braille_transcription.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    with open(out_dir / 'braille_geometry_report.txt', 'w', encoding='utf-8') as f:
        f.write(f'rotation_deg={np.degrees(angle):.4f}\n')
        f.write(f'n_points_filtered={len(rot_df)}\n')
        f.write(f'n_dot_rows={len(row_centers)}\n')
        f.write(f'n_dot_cols={len(col_centers)}\n')
        f.write(f'n_cells={len(cells_df)}\n')
        for k,v in corners.items():
            f.write(f'{k}={v}\n')
    diagnostic_plot(rot_df, row_centers, col_centers, cells_df, out_dir / 'braille_grid_diagnostics.png')

if __name__ == '__main__':
    main()
