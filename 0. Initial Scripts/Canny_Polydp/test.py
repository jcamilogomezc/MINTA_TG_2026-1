from canny_polydp import detectar_esquinas_hoja
from perspective_transform import transformar_perspectiva
import cv2
import os
import numpy as np

# --- Funciones de visualización ---

def mostrar_imagen_ajustada(titulo, imagen, max_ancho=1200, max_alto=800):
    """Muestra una imagen redimensionada para ajustarse a la pantalla."""
    alto, ancho = imagen.shape[:2]
    escala_ancho = max_ancho / ancho
    escala_alto = max_alto / alto
    escala = min(escala_ancho, escala_alto, 1.0)  # No agrandar, solo reducir

    if escala < 1.0:
        nuevo_ancho = int(ancho * escala)
        nuevo_alto = int(alto * escala)
        imagen_redimensionada = cv2.resize(imagen, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)
    else:
        imagen_redimensionada = imagen

    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo, imagen_redimensionada.shape[1], imagen_redimensionada.shape[0])
    cv2.imshow(titulo, imagen_redimensionada)


def mostrar_imagen_redimensionable(titulo, imagen, ancho_inicial=800, alto_inicial=600):
    """Muestra una imagen en una ventana que el usuario puede redimensionar manualmente."""
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo, ancho_inicial, alto_inicial)
    cv2.imshow(titulo, imagen)


# --- Configuración ---
USAR_AJUSTE_AUTOMATICO = True
MAX_ANCHO_VENTANA = 1200   # Ajusta según tu pantalla
MAX_ALTO_VENTANA = 800     # Ajusta según tu pantalla

# --- Carga de imagen ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(BASE_DIR, 'foto_hoja_txt.jpeg')

# Unicode-safe imread para Windows
img_array = np.fromfile(img_path, dtype=np.uint8)
imagen_cargada = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
if imagen_cargada is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen: {img_path}")

# --- Detección de esquinas ---
esquinas = detectar_esquinas_hoja(img_path)
print("Esquinas detectadas:")
print(f"  Arriba-izquierda: {esquinas[0]}")
print(f"  Arriba-derecha:   {esquinas[1]}")
print(f"  Abajo-derecha:    {esquinas[2]}")
print(f"  Abajo-izquierda:  {esquinas[3]}")

# Ver pasos intermedios
esquinas, pasos = detectar_esquinas_hoja(img_path, mostrar_pasos=True)

# Aplicar transformación de perspectiva
imagen_corregida = transformar_perspectiva(pasos["original"], esquinas)

# --- Mostrar ventanas ---
ventanas = {
    "Original":                pasos["original"],
    "Bordes Canny":            pasos["bordes"],
    "Contorno Detectado":      pasos["contorno_detectado"],
    "Vista Corregida Ortogonal": imagen_corregida,
}

for titulo, img in ventanas.items():
    if USAR_AJUSTE_AUTOMATICO:
        mostrar_imagen_ajustada(titulo, img, MAX_ANCHO_VENTANA, MAX_ALTO_VENTANA)
    else:
        mostrar_imagen_redimensionable(titulo, img)

print("Presiona cualquier tecla para cerrar las ventanas...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# Guardar resultado
cv2.imwrite("hoja_corregida.jpeg", imagen_corregida)
print("Imagen corregida guardada como hoja_corregida.jpeg")