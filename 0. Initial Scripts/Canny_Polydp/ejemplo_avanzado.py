# Ejemplo avanzado: Escaneo a tamaño A4 estándar
from canny_polydp import detectar_esquinas_hoja
from perspective_transform import transformar_perspectiva, transformar_con_dimensiones
import cv2

# Detectar esquinas
imagen_path = 'foto_hoja_txt.jpeg'
esquinas = detectar_esquinas_hoja(imagen_path)
imagen = cv2.imread(imagen_path)

# Opción 1: Transformación automática (preserva proporciones originales)
resultado_auto = transformar_perspectiva(imagen, esquinas)

# Opción 2: Transformación a tamaño A4 (297mm x 210mm a 300 DPI)
# A4 a 300 DPI = 3508 x 2480 píxeles
resultado_a4 = transformar_con_dimensiones(imagen, esquinas, ancho=2480, alto=3508)

# Opción 3: Tamaño personalizado (por ejemplo, HD)
resultado_hd = transformar_con_dimensiones(imagen, esquinas, ancho=1920, alto=1080)

# Mostrar comparación
cv2.imshow('Original', imagen)
cv2.imshow('Auto-dimensiones', resultado_auto)
cv2.imshow('Tamaño A4 (300 DPI)', resultado_a4)
cv2.imshow('Tamaño HD', resultado_hd)

print(f"Dimensiones automáticas: {resultado_auto.shape[:2]}")
print(f"Dimensiones A4: {resultado_a4.shape[:2]}")
print(f"Dimensiones HD: {resultado_hd.shape[:2]}")

cv2.waitKey(0)
cv2.destroyAllWindows()

# Guardar resultados
cv2.imwrite('resultado_a4.jpeg', resultado_a4)
print("\n✓ Guardado como 'resultado_a4.jpeg'")
