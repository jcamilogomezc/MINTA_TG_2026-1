import cv2
import numpy as np
from pathlib import Path
import argparse
from PIL import Image

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_AVAILABLE = True
except Exception:
    HEIF_AVAILABLE = False


SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.heic', '.heif'}


def load_image(path: str) -> np.ndarray:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f'Formato no soportado: {ext}. Usa uno de: {sorted(SUPPORTED_EXTS)}')

    if ext in {'.heic', '.heif'}:
        if not HEIF_AVAILABLE:
            raise ImportError(
                'Para leer archivos HEIC/HEIF instala: pip install pillow pillow-heif'
            )
        pil_img = Image.open(str(p)).convert('RGB')
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    image = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'No se pudo abrir la imagen: {path}')
    return image


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def perspective_from_points(image: np.ndarray, pts: np.ndarray, out_size=None) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_w = int(max(width_a, width_b))
    max_h = int(max(height_a, height_b))
    if out_size is not None:
        max_w, max_h = out_size
    dst = np.array([
        [0, 0],
        [max_w - 1, 0],
        [max_w - 1, max_h - 1],
        [0, max_h - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_w, max_h), flags=cv2.INTER_CUBIC)


def auto_detect_page(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('No se pudo detectar la hoja automáticamente.')
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:10]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    rect = cv2.minAreaRect(contours[0])
    return cv2.boxPoints(rect)


def enhance_braille(gray: np.ndarray):
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    den = cv2.bilateralFilter(gray, 7, 35, 35)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    local = clahe.apply(den)
    blackhat = cv2.morphologyEx(local, cv2.MORPH_BLACKHAT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    whitehat = cv2.morphologyEx(local, cv2.MORPH_TOPHAT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    embossed = cv2.addWeighted(local, 1.2, blackhat, 2.0, 0)
    embossed = cv2.addWeighted(embossed, 1.0, whitehat, 0.5, 0)
    blur = cv2.GaussianBlur(embossed, (0, 0), 2.2)
    sharpen = cv2.addWeighted(embossed, 1.5, blur, -0.5, 0)
    binary = cv2.adaptiveThreshold(
        sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 7
    )
    clean = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    return local, blackhat, sharpen, clean


def stack_preview(images, labels, cols=2):
    tiles = []
    for img, label in zip(images, labels):
        if len(img.shape) == 2:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            vis = img.copy()
        cv2.putText(vis, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(vis)
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    norm = [cv2.resize(t, (w, h)) for t in tiles]
    rows = []
    for i in range(0, len(norm), cols):
        row = norm[i:i+cols]
        if len(row) < cols:
            row += [np.zeros_like(norm[0]) for _ in range(cols - len(row))]
        rows.append(np.hstack(row))
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser(description='Preprocesamiento para lectura automática de braille.')
    ap.add_argument('input', help='Ruta de la imagen de entrada (.jpg, .png, .heic, etc.)')
    ap.add_argument('--output-dir', default='output/resultados_braille', help='Carpeta de salida')
    ap.add_argument('--points', nargs=8, type=float,
                    metavar=('x1','y1','x2','y2','x3','y3','x4','y4'),
                    help='Cuatro puntos manuales para la perspectiva')
    ap.add_argument('--width', type=int, default=None, help='Ancho deseado tras rectificación')
    ap.add_argument('--height', type=int, default=None, help='Alto deseado tras rectificación')
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = load_image(args.input)

    if args.points:
        pts = np.array(args.points, dtype=np.float32).reshape(4, 2)
    else:
        pts = auto_detect_page(image)

    out_size = None
    if args.width and args.height:
        out_size = (args.width, args.height)

    warped = perspective_from_points(image, pts, out_size=out_size)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    local, blackhat, sharpen, binary = enhance_braille(gray)

    points_img = image.copy()
    for p in order_points(pts).astype(int):
        cv2.circle(points_img, tuple(p), 12, (0, 255, 0), -1)

    preview = stack_preview(
        [points_img, warped, local, blackhat, sharpen, binary],
        ['puntos/pagina', 'rectificada', 'clahe', 'blackhat', 'realce', 'binaria'],
        cols=2
    )

    cv2.imwrite(str(out_dir / '01_puntos_detectados.png'), points_img)
    cv2.imwrite(str(out_dir / '02_rectificada.png'), warped)
    cv2.imwrite(str(out_dir / '03_clahe.png'), local)
    cv2.imwrite(str(out_dir / '04_blackhat.png'), blackhat)
    cv2.imwrite(str(out_dir / '05_realce.png'), sharpen)
    cv2.imwrite(str(out_dir / '06_binaria_braille.png'), binary)
    cv2.imwrite(str(out_dir / '00_preview_pipeline.png'), preview)

    print(f'Resultados guardados en: {out_dir.resolve()}')


if __name__ == '__main__':
    main()