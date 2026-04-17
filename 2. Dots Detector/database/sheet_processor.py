import os
import cv2
import numpy as np


def cargar_imagen_unicode_safe(imagen_path):
    img_array = np.fromfile(imagen_path, dtype=np.uint8)
    imagen = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if imagen is None:
        raise ValueError(f"No se pudo cargar la imagen: {imagen_path}")
    return imagen


def guardar_imagen_unicode_safe(output_path, imagen, calidad=95):
    ext = os.path.splitext(output_path)[1].lower()

    if ext in [".jpg", ".jpeg"]:
        success, encoded = cv2.imencode(
            ".jpg",
            imagen,
            [cv2.IMWRITE_JPEG_QUALITY, calidad]
        )
    else:
        success, encoded = cv2.imencode(ext, imagen)

    if not success:
        raise ValueError(f"No se pudo guardar la imagen: {output_path}")

    encoded.tofile(output_path)


def ordenar_esquinas(pts):
    pts = np.array(pts, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def redimensionar_para_deteccion(imagen, altura=1200):
    h, w = imagen.shape[:2]
    ratio = h / float(altura)

    if h <= altura:
        return imagen.copy(), 1.0

    nueva = cv2.resize(imagen, (int(w / ratio), altura), interpolation=cv2.INTER_AREA)
    return nueva, ratio


def _tamano_kernel_morfologia(h, w):
    lado = int(round(min(h, w) * 0.012))
    lado = max(15, min(lado, 51))
    if lado % 2 == 0:
        lado += 1
    return lado


def crear_mascara_papel(gray):
    """
    Máscara binaria del papel claro sobre fondo oscuro (hojas con braille, espiral, etc.).
    Otsu + umbral relajado + cierre morfológico para unir textura del braille y borde de espiral.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    umbral = max(10.0, float(otsu_val) * 0.82)
    mascara = (blur > umbral).astype(np.uint8) * 255

    kh = _tamano_kernel_morfologia(gray.shape[0], gray.shape[1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh, kh))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    k_peq = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k_peq, iterations=1)

    return mascara, float(otsu_val)


def crear_mascara_papel_alternativa(gray):
    """Respaldo si el fondo no es tan oscuro: CLAHE + Otsu."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(eq, (5, 5), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    umbral = max(10.0, float(otsu_val) * 0.88)
    mascara = (blur > umbral).astype(np.uint8) * 255
    kh = _tamano_kernel_morfologia(gray.shape[0], gray.shape[1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh, kh))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mascara


def _mascara_sin_reflejos_borde(mascara):
    """
    Quita componentes claras pequeñas que tocan el borde (p. ej. reflejos en la mesa),
    sin borrar la hoja si también toca el marco: solo se eliminan CC con área
    pequeña respecto a la mayor CC.
    """
    h, w = mascara.shape[:2]
    binaria = (mascara > 127).astype(np.uint8)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    if nlab <= 2:
        return mascara

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) else 0
    if max_area < 0.05 * h * w:
        return mascara

    umbral_peq = max(0.12 * max_area, 0.01 * h * w)
    out = np.zeros_like(mascara)

    for lbl in range(1, nlab):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < umbral_peq:
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[lbl, cv2.CC_STAT_WIDTH])
            y1 = y0 + int(stats[lbl, cv2.CC_STAT_HEIGHT])
            toca = x0 <= 1 or y0 <= 1 or x1 >= w - 2 or y1 >= h - 2
            if toca:
                continue
        out[labels == lbl] = 255

    if cv2.countNonZero(out) < 0.06 * h * w:
        return mascara
    return out


def _puntuar_cuadrilatero_papel(gray, pts):
    """
    Puntuación alta = interior claro (papel) y borde interno no oscuro (menos mesa en el rectángulo).
    """
    h, w = gray.shape[:2]
    pts_i = pts.astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_i.reshape(-1, 1, 2)], 255)
    area = cv2.countNonZero(mask)
    if area < 0.08 * h * w:
        return -1e9

    mean_inside, _ = cv2.meanStdDev(gray, mask=mask)
    mean_inside = float(mean_inside[0][0])

    ksz = max(5, int(round(min(h, w) * 0.025)))
    if ksz % 2 == 0:
        ksz += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksz, ksz))
    inner = cv2.erode(mask, kernel, iterations=1)
    if cv2.countNonZero(inner) < 0.03 * h * w:
        inner = mask

    mean_core, _ = cv2.meanStdDev(gray, mask=inner)
    mean_core = float(mean_core[0][0])

    ring = cv2.subtract(mask, inner)
    if cv2.countNonZero(ring) > 50:
        mean_ring, _ = cv2.meanStdDev(gray, mask=ring)
        mean_ring = float(mean_ring[0][0])
    else:
        mean_ring = mean_inside

    if mean_ring < 95:
        penal_borde = (95.0 - mean_ring) * 1.5
    else:
        penal_borde = 0.0

    tl, tr, br, bl = ordenar_esquinas(pts)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if width < 1 or height < 1:
        return -1e9
    aspect = max(width, height) / (min(width, height) + 1e-6)
    penal_aspecto = max(0.0, aspect - 2.2) * 8.0

    score = (
        0.55 * mean_core
        + 0.25 * mean_inside
        + 0.20 * mean_ring
        - penal_borde
        - penal_aspecto
        + 5.0 * (area / (h * w))
    )
    return score


def _cuatro_puntos_desde_contorno(contorno, shape_hw):
    h, w = shape_hw[:2]
    area_img = float(h * w)
    area = cv2.contourArea(contorno)
    if area < 0.08 * area_img:
        return None

    peri = cv2.arcLength(contorno, True)
    for eps_factor in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06):
        approx = cv2.approxPolyDP(contorno, eps_factor * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            pts = ordenar_esquinas(pts)
            if cv2.contourArea(pts.reshape(-1, 1, 2)) < 0.08 * area_img:
                continue
            return pts

    hull = cv2.convexHull(contorno)
    peri_h = cv2.arcLength(hull, True)
    for eps_factor in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps_factor * peri_h, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            return ordenar_esquinas(pts)

    rect = cv2.minAreaRect(contorno)
    box = cv2.boxPoints(rect).astype(np.float32)
    return ordenar_esquinas(box)


def encontrar_hoja_por_mascara(gray, shape_bgr):
    """
    Detecta el cuadrilátero de la hoja a partir de la máscara del papel.
    Evalúa varios contornos y elige el que mejor encaja con papel (luminosidad / borde),
    no solo el de mayor área, para evitar reflejos en la mesa o regiones incorrectas.
    """
    candidatos = [
        crear_mascara_papel(gray)[0],
        crear_mascara_papel_alternativa(gray),
    ]

    mejor_pts = None
    mejor_score = -1e18

    for mascara in candidatos:
        mascara = _mascara_sin_reflejos_borde(mascara)
        cnts, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:8]
        for c in cnts:
            pts = _cuatro_puntos_desde_contorno(c, shape_bgr)
            if pts is None:
                continue
            sc = _puntuar_cuadrilatero_papel(gray, pts)
            if sc > mejor_score:
                mejor_score = sc
                mejor_pts = pts

    if mejor_pts is not None and mejor_score > -1e17:
        return mejor_pts, "mascara_papel"

    return None, None


def preprocesar_para_bordes(imagen):
    gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    med = np.median(blur)
    low = int(max(0, 0.66 * med))
    high = int(min(255, 1.33 * med))
    edged = cv2.Canny(blur, low, high)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.dilate(edged, kernel, iterations=2)
    edged = cv2.erode(edged, kernel, iterations=1)

    return gray, blur, edged


def puntuar_contorno(contorno, shape):
    h, w = shape[:2]
    area_img = h * w
    area = cv2.contourArea(contorno)

    if area < 0.08 * area_img:
        return -1e9

    peri = cv2.arcLength(contorno, True)
    approx = cv2.approxPolyDP(contorno, 0.02 * peri, True)

    if len(approx) < 4:
        return -1e9

    x, y, wc, hc = cv2.boundingRect(contorno)
    rect_area = max(wc * hc, 1)
    rectangularidad = area / rect_area

    centro_x = x + wc / 2
    centro_y = y + hc / 2
    dist_centro = np.sqrt((centro_x - w / 2) ** 2 + (centro_y - h / 2) ** 2)
    dist_max = np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
    centralidad = 1.0 - dist_centro / (dist_max + 1e-6)

    score = 3.0 * (area / area_img) + 1.5 * rectangularidad + 1.0 * centralidad
    return score


def encontrar_contorno_documento(edged, original_shape):
    contornos, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=lambda c: cv2.contourArea(c), reverse=True)[:20]

    mejor_contorno = None
    mejor_score = -1e9
    mejor_approx = None

    for contorno in contornos:
        score = puntuar_contorno(contorno, original_shape)
        if score < -1e8:
            continue

        peri = cv2.arcLength(contorno, True)

        for eps_factor in [0.015, 0.02, 0.03, 0.04, 0.05]:
            approx = cv2.approxPolyDP(contorno, eps_factor * peri, True)

            if len(approx) == 4:
                pts = approx.reshape(4, 2)
                pts = ordenar_esquinas(pts)

                area_poly = cv2.contourArea(pts.reshape(-1, 1, 2))
                if area_poly < 0.08 * original_shape[0] * original_shape[1]:
                    continue

                score_total = score + 1.0
                if cv2.isContourConvex(approx):
                    score_total += 0.5

                if score_total > mejor_score:
                    mejor_score = score_total
                    mejor_contorno = contorno
                    mejor_approx = pts

    if mejor_approx is not None:
        return mejor_approx, "canny_approxPolyDP"

    if contornos:
        contorno = max(contornos, key=cv2.contourArea)
        rect = cv2.minAreaRect(contorno)
        box = cv2.boxPoints(rect)
        box = ordenar_esquinas(box)
        return box, "canny_minAreaRect"

    return None, None


def refinar_esquinas_subpix(gray, pts):
    """Refina esquinas con cornerSubPix; gray y pts deben estar en el mismo sistema de coordenadas."""
    if pts is None or len(pts) != 4:
        return pts
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    corners = pts.reshape(-1, 1, 2).astype(np.float32)
    cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criterio)
    return corners.reshape(-1, 2).astype(np.float32)


def encontrar_cuadrilatero_hoja(imagen_small):
    """
    Combina detección por máscara (papel claro / braille / espiral) y respaldo Canny.
    Devuelve esquinas en coordenadas de imagen_small.
    """
    gray = cv2.cvtColor(imagen_small, cv2.COLOR_BGR2GRAY)
    esquinas, metodo = encontrar_hoja_por_mascara(gray, imagen_small.shape)

    if esquinas is None:
        _, _, edged = preprocesar_para_bordes(imagen_small)
        esquinas, metodo = encontrar_contorno_documento(edged, imagen_small.shape)

    if esquinas is None:
        return None, None

    esquinas = refinar_esquinas_subpix(gray, esquinas)
    return esquinas, metodo


def transformar_perspectiva(imagen, pts):
    rect = ordenar_esquinas(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b), 100)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b), 100)

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(imagen, m, (max_width, max_height))

    return warped


def normalizar_orientacion(imagen):
    h, w = imagen.shape[:2]
    if w > h:
        imagen = cv2.rotate(imagen, cv2.ROTATE_90_CLOCKWISE)
    return imagen


def mejorar_documento(imagen):
    gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

    enhanced = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )

    enhanced = cv2.medianBlur(enhanced, 3)
    return enhanced


def recortar_margen(imagen, margen=10):
    h, w = imagen.shape[:2]
    if h <= 2 * margen or w <= 2 * margen:
        return imagen
    return imagen[margen : h - margen, margen : w - margen]


def procesar_una_imagen(
    input_path,
    output_path,
    calidad=95,
    mejorar=False,
    debug=False,
    altura_deteccion=1200,
):
    original = cargar_imagen_unicode_safe(input_path)
    imagen_small, ratio = redimensionar_para_deteccion(original, altura=altura_deteccion)

    esquinas_small, metodo = encontrar_cuadrilatero_hoja(imagen_small)

    if esquinas_small is None:
        raise ValueError("No se pudo detectar el documento")

    if ratio != 1.0:
        esquinas = esquinas_small * ratio
    else:
        esquinas = esquinas_small.copy()

    warped = transformar_perspectiva(original, esquinas)
    warped = normalizar_orientacion(warped)
    warped = recortar_margen(warped, margen=10)

    if mejorar:
        salida = mejorar_documento(warped)
    else:
        salida = warped

    guardar_imagen_unicode_safe(output_path, salida, calidad=calidad)

    if debug:
        dbg = imagen_small.copy()
        pts_int = esquinas_small.astype(int)
        cv2.polylines(dbg, [pts_int.reshape(-1, 1, 2)], True, (0, 255, 0), 3)
        for p in pts_int:
            cv2.circle(dbg, tuple(p), 8, (0, 0, 255), -1)

        return output_path, {
            "detected": dbg,
            "method": metodo,
        }

    return output_path
