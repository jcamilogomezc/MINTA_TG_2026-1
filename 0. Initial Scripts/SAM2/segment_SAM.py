from canny_polydp import detectar_esquinas_hoja
from perspective_transform import transformar_perspectiva
import cv2
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# SAM 2 imports
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ruta absoluta al proyecto raíz (sube desde 0. Initial Scripts/SAM2/)
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

SAM2_CHECKPOINT = os.path.join(PROJECT_ROOT, "checkpoints", "sam2.1_hiera_large.pt")
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_l.yaml"

# Verificación temprana
if not os.path.exists(SAM2_CHECKPOINT):
    raise FileNotFoundError(f"Checkpoint no encontrado: {SAM2_CHECKPOINT}")
else:
    print(f"  Checkpoint encontrado: {SAM2_CHECKPOINT}")

# Modo: "automatico" o "punto"
MODO = "punto"

# Si MODO = "punto", define la coordenada (x, y) dentro de la hoja
PUNTO_X = None   # ej: 640   (se calcula automáticamente si None)
PUNTO_Y = None   # ej: 480

# ─────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ─────────────────────────────────────────────

def mostrar_imagen(titulo, imagen, ancho=900, alto=700):
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)   # ← un solo guion bajo
    cv2.resizeWindow(titulo, ancho, alto)
    cv2.imshow(titulo, imagen)

def cargar_imagen_unicode(path):
    """imread seguro para rutas con caracteres Unicode en Windows."""
    arr = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {path}")
    return img


def mascara_a_bgr(mascara_bool):
    """Convierte máscara booleana a imagen BGR verde sobre negro."""
    resultado = np.zeros((*mascara_bool.shape, 3), dtype=np.uint8)
    resultado[mascara_bool] = (0, 255, 0)
    return resultado


def superponer_mascara(imagen_bgr, mascara_bool, alpha=0.45, color=(0, 255, 0)):
    """Superpone la máscara semitransparente sobre la imagen original."""
    overlay = imagen_bgr.copy()
    overlay[mascara_bool] = color
    return cv2.addWeighted(imagen_bgr, 1 - alpha, overlay, alpha, 0)


def seleccionar_mascara_hoja(mascaras):
    """
    De todas las máscaras generadas automáticamente, selecciona
    la más grande (que corresponde a la hoja).
    """
    return max(mascaras, key=lambda m: m["area"])


def punto_central_imagen(imagen):
    """Devuelve el centro geométrico de la imagen como prompt."""
    h, w = imagen.shape[:2]
    return w // 2, h // 2


# ─────────────────────────────────────────────
# CARGAR MODELO SAM 2
# ─────────────────────────────────────────────
print("Cargando modelo SAM 2...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Dispositivo: {device}")

sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=device)
print("  Modelo cargado.")

# ─────────────────────────────────────────────
# CARGAR IMAGEN
# ─────────────────────────────────────────────
IMAGEN_PATH = os.path.join(BASE_DIR, 'foto_hoja_txt.jpeg')
imagen_bgr = cargar_imagen_unicode(IMAGEN_PATH)
imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)  # SAM 2 espera RGB
print(f"Imagen cargada: {imagen_bgr.shape[1]}x{imagen_bgr.shape[0]} px")

# ─────────────────────────────────────────────
# SEGMENTACIÓN CON SAM 2
# ─────────────────────────────────────────────
mascara_hoja = None

if MODO == "automatico":
    print("\n[MODO AUTOMÁTICO] Generando máscaras...")
    generador = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=32,           # densidad de puntos en la grilla
        pred_iou_thresh=0.88,         # umbral de calidad de máscara
        stability_score_thresh=0.95,  # umbral de estabilidad
        min_mask_region_area=5000,    # ignorar regiones muy pequeñas
    )
    mascaras = generador.generate(imagen_rgb)
    print(f"  {len(mascaras)} máscaras generadas.")

    anotacion = seleccionar_mascara_hoja(mascaras)
    mascara_hoja = anotacion["segmentation"]  # array bool H x W
    print(f"  Máscara seleccionada — área: {anotacion['area']} px²  |  score: {anotacion['predicted_iou']:.3f}")

elif MODO == "punto":
    print("\n[MODO PUNTO] Segmentando con prompt de punto...")
    predictor = SAM2ImagePredictor(sam2_model)
    predictor.set_image(imagen_rgb)

    # Usar centro si no se especificó punto
    px = PUNTO_X if PUNTO_X is not None else punto_central_imagen(imagen_bgr)[0]
    py = PUNTO_Y if PUNTO_Y is not None else punto_central_imagen(imagen_bgr)[1]
    print(f"  Prompt punto: ({px}, {py})")

    puntos  = np.array([[px, py]])
    etiquetas = np.array([1])   # 1 = foreground

    with torch.inference_mode():
        mascaras, scores, _ = predictor.predict(
            point_coords=puntos,
            point_labels=etiquetas,
            multimask_output=True,   # SAM 2 devuelve 3 candidatos
        )

    # Seleccionar la máscara con mayor score
    mejor_idx  = np.argmax(scores)
    mascara_hoja = mascaras[mejor_idx].astype(bool)
    print(f"  Máscara seleccionada — score: {scores[mejor_idx]:.3f}")

else:
    raise ValueError(f"MODO inválido: '{MODO}'. Usa 'automatico' o 'punto'.")

# ─────────────────────────────────────────────
# POST-PROCESO: EXTRAER CONTORNO Y ESQUINAS
# ─────────────────────────────────────────────
print("\nExtrayendo esquinas desde la máscara SAM 2...")

# Convertir máscara booleana a uint8
mascara_uint8 = (mascara_hoja.astype(np.uint8)) * 255

# Encontrar contornos sobre la máscara
contornos, _ = cv2.findContours(mascara_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contorno_hoja = max(contornos, key=cv2.contourArea)

# Aproximar polígono para obtener las 4 esquinas
perimetro = cv2.arcLength(contorno_hoja, True)
epsilon    = 0.02 * perimetro
approx     = cv2.approxPolyDP(contorno_hoja, epsilon, True)

if len(approx) != 4:
    print(f"  ⚠ approxPolyDP devolvió {len(approx)} puntos. Usando hull convexo + bounding box.")
    hull = cv2.convexHull(contorno_hoja)
    rect = cv2.minAreaRect(hull)
    approx = cv2.boxPoints(rect).reshape(4, 1, 2).astype(np.int32)

esquinas_sam2 = approx.reshape(4, 2).astype(np.float32)

# Ordenar: arriba-izq, arriba-der, abajo-der, abajo-izq
from canny_polydp import ordenar_esquinas
esquinas_sam2 = ordenar_esquinas(esquinas_sam2)
print(f"  Esquinas SAM 2:\n    TL={esquinas_sam2[0]}  TR={esquinas_sam2[1]}")
print(f"    BR={esquinas_sam2[2]}  BL={esquinas_sam2[3]}")

# También detectar con Canny para comparar
print("\nDetectando esquinas con Canny+PolyDP (método original)...")
try:
    esquinas_canny, pasos = detectar_esquinas_hoja(IMAGEN_PATH, mostrar_pasos=True)
    imagen_canny_con_contorno = pasos["contorno_detectado"]
    print("  Esquinas Canny:", esquinas_canny)
except Exception as e:
    print(f"  ⚠ Canny falló: {e}")
    esquinas_canny = None

# ─────────────────────────────────────────────
# TRANSFORMACIÓN DE PERSPECTIVA
# ─────────────────────────────────────────────
imagen_corregida_sam2 = transformar_perspectiva(imagen_bgr, esquinas_sam2)

if esquinas_canny is not None:
    imagen_corregida_canny = transformar_perspectiva(pasos["original"], esquinas_canny)

# ─────────────────────────────────────────────
# VISUALIZACIÓN
# ─────────────────────────────────────────────
# Dibujar esquinas SAM 2 sobre la imagen original
debug_sam2 = imagen_bgr.copy()
for pt in esquinas_sam2.astype(int):
    cv2.circle(debug_sam2, tuple(pt), 12, (0, 0, 255), -1)
cv2.polylines(debug_sam2, [esquinas_sam2.astype(int)], True, (0, 255, 0), 3)

ventanas = {
    "Original":              imagen_bgr,
    "Máscara SAM 2":         superponer_mascara(imagen_bgr, mascara_hoja),
    "Esquinas SAM 2":        debug_sam2,
    "Perspectiva SAM 2":     imagen_corregida_sam2,
}

if esquinas_canny is not None:
    ventanas["Perspectiva Canny"] = imagen_corregida_canny

for titulo, img in ventanas.items():
    mostrar_imagen(titulo, img)

print("\nPresiona cualquier tecla para cerrar...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# ─────────────────────────────────────────────
# GUARDAR RESULTADOS
# ─────────────────────────────────────────────
cv2.imwrite("hoja_sam2.jpeg",   imagen_corregida_sam2)
cv2.imwrite("mascara_sam2.png", mascara_uint8)
print("Guardado: hoja_sam2.jpeg  |  mascara_sam2.png")