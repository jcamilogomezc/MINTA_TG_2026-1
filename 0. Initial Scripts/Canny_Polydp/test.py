# Uso básico con ajuste de tamaño de ventanas
from canny_polydp import detectar_esquinas_hoja
from perspective_transform import transformar_perspectiva
import cv2
import os


def mostrar_imagen_ajustada(titulo, imagen, max_ancho=1200, max_alto=800):
    """
    Muestra una imagen redimensionada para ajustarse a la pantalla.
    
    Args:
        titulo: Nombre de la ventana
        imagen: Array numpy de la imagen
        max_ancho: Ancho máximo en píxeles
        max_alto: Alto máximo en píxeles
    """
    # Obtener dimensiones originales
    alto, ancho = imagen.shape[:2]
    
    # Calcular factor de escala
    escala_ancho = max_ancho / ancho
    escala_alto = max_alto / alto
    escala = min(escala_ancho, escala_alto, 1.0)  # No agrandar, solo reducir
    
    # Redimensionar si es necesario
    if escala < 1.0:
        nuevo_ancho = int(ancho * escala)
        nuevo_alto = int(alto * escala)
        imagen_redimensionada = cv2.resize(imagen, (nuevo_ancho, nuevo_alto), 
                                          interpolation=cv2.INTER_AREA)
    else:
        imagen_redimensionada = imagen
    
    # Mostrar imagen
    cv2.imshow(titulo, imagen_redimensionada)


def mostrar_imagen_redimensionable(titulo, imagen):
    """
    Muestra una imagen en una ventana que el usuario puede redimensionar manualmente.
    
    Args:
        titulo: Nombre de la ventana
        imagen: Array numpy de la imagen
    """
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.imshow(titulo, imagen)


# ==============================================================================
# CONFIGURACIÓN DE VISUALIZACIÓN
# ==============================================================================

# Opción 1: Ajustar tamaño automáticamente (RECOMENDADO)
USAR_AJUSTE_AUTOMATICO = True
MAX_ANCHO_VENTANA = 1200  # Ajusta según tu pantalla
MAX_ALTO_VENTANA = 800    # Ajusta según tu pantalla

# Opción 2: Ventanas redimensionables manualmente
USAR_VENTANAS_REDIMENSIONABLES = False


# ==============================================================================
# PROCESAMIENTO
# ==============================================================================

# Construye la ruta relativa a la ubicación del propio script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
img = os.path.join(BASE_DIR, 'foto_hoja_txt.jpeg')

esquinas = detectar_esquinas_hoja(img)
print("Esquinas detectadas:")
print(f"Arriba-izquierda: {esquinas[0]}")
print(f"Arriba-derecha: {esquinas[1]}")
print(f"Abajo-derecha: {esquinas[2]}")
print(f"Abajo-izquierda: {esquinas[3]}")

# Ver pasos intermedios
esquinas, pasos = detectar_esquinas_hoja(img, mostrar_pasos=True)

# Aplicar transformación de perspectiva
imagen_corregida = transformar_perspectiva(pasos['original'], esquinas)


# ==============================================================================
# VISUALIZACIÓN
# ==============================================================================

if USAR_VENTANAS_REDIMENSIONABLES:
    # Opción 2: Ventanas que puedes redimensionar manualmente
    mostrar_imagen_redimensionable('Original', pasos['original'])
    mostrar_imagen_redimensionable('Bordes Canny', pasos['bordes'])
    mostrar_imagen_redimensionable('Contorno Detectado', pasos['contorno_detectado'])
    mostrar_imagen_redimensionable('Vista Corregida (Ortogonal)', imagen_corregida)
    
elif USAR_AJUSTE_AUTOMATICO:
    # Opción 1: Ajuste automático al tamaño de pantalla
    mostrar_imagen_ajustada('Original', pasos['original'], MAX_ANCHO_VENTANA, MAX_ALTO_VENTANA)
    mostrar_imagen_ajustada('Bordes Canny', pasos['bordes'], MAX_ANCHO_VENTANA, MAX_ALTO_VENTANA)
    mostrar_imagen_ajustada('Contorno Detectado', pasos['contorno_detectado'], 
                           MAX_ANCHO_VENTANA, MAX_ALTO_VENTANA)
    mostrar_imagen_ajustada('Vista Corregida (Ortogonal)', imagen_corregida, 
                           MAX_ANCHO_VENTANA, MAX_ALTO_VENTANA)
else:
    # Sin ajuste (puede salirse de la pantalla)
    cv2.imshow('Original', pasos['original'])
    cv2.imshow('Bordes Canny', pasos['bordes'])
    cv2.imshow('Contorno Detectado', pasos['contorno_detectado'])
    cv2.imshow('Vista Corregida (Ortogonal)', imagen_corregida)

print("\nPresiona cualquier tecla para cerrar las ventanas...")
cv2.waitKey(0)
cv2.destroyAllWindows()


# Opcional: Guardar resultado
cv2.imwrite('hoja_corregida.jpeg', imagen_corregida)
print("\n✓ Imagen corregida guardada como 'hoja_corregida.jpeg'")