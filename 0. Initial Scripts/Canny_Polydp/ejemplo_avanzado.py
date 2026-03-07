from canny_polydp import detectar_esquinas_hoja
from perspective_transform import transformar_perspectiva, transformar_con_dimensiones
import cv2
import os
import numpy as np

# Ejemplo avanzado: Escaneo a tamaño A4 estándar

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
imagen_path = os.path.join(BASE_DIR, 'foto_hoja_txt.jpeg')

esquinas = detectar_esquinas_hoja(imagen_path)

# Unicode-safe imread for Windows
img_array = np.fromfile(imagen_path, dtype=np.uint8)
imagen = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
if imagen is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen: {imagen_path}")

# Opción 1: Transformación automática (preserva proporciones originales)
resultado_auto = transformar_perspectiva(imagen, esquinas)

# A4 a 300 DPI (3508 x 2480 píxeles)
resultado_a4 = transformar_con_dimensiones(imagen, esquinas, ancho=2480, alto=3508)

# Opción 3: Tamaño personalizado (por ejemplo, HD)
resultado_hd = transformar_con_dimensiones(imagen, esquinas, ancho=1920, alto=1080)

# Mostrar comparación con ventanas redimensionables
ventanas = {
    "Original": imagen,
    "Auto-dimensiones": resultado_auto,
    "Tamaño A4 300 DPI": resultado_a4,
    "Tamaño HD": resultado_hd,
}

for nombre, img in ventanas.items():
    cv2.namedWindow(nombre, cv2.WINDOW_NORMAL)      # permite redimensionar
    cv2.resizeWindow(nombre, 800, 600)              # tamaño inicial al abrir
    cv2.imshow(nombre, img)

print(f"Dimensiones automáticas: {resultado_auto.shape[:2]}")
print(f"Dimensiones A4: {resultado_a4.shape[:2]}")
print(f"Dimensiones HD: {resultado_hd.shape[:2]}")

cv2.waitKey(0)
cv2.destroyAllWindows()

# Guardar resultados
cv2.imwrite("resultado_a4.jpeg", resultado_a4)
print("Guardado como resultado_a4.jpeg")