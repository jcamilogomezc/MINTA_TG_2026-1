import cv2
import numpy as np


def transformar_perspectiva(imagen, esquinas, tipo_documento='A4', metodo='ratio'):
    """
    Aplica transformación de perspectiva para corregir la vista angular de una hoja.

    Args:
        imagen: Array numpy de la imagen BGR
        esquinas: Array de forma (4, 2) con coordenadas [x, y] ordenadas como:
                  [arriba-izq, arriba-der, abajo-der, abajo-izq]
        tipo_documento: 'A4', 'carta', o None para cálculo automático
        metodo: 'ratio' (recomendado), 'promedio', o 'max' (original)

    Returns:
        imagen_corregida: Imagen con vista ortogonal (desde arriba)
    """
    (tl, tr, br, bl) = esquinas

    # Calcular anchos
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    
    # Calcular altos
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))

    # SOLUCIÓN 1: Usar ratio conocido (RECOMENDADO)
    if metodo == 'ratio':
        ratios = {
            'A4': 297 / 210,      # 1.414
            'carta': 11 / 8.5,    # 1.294
            'cuadrado': 1.0
        }
        ratio = ratios.get(tipo_documento, 297 / 210)
        maxWidth = max(int(widthA), int(widthB))
        maxHeight = int(maxWidth * ratio)
    
    # SOLUCIÓN 2: Usar promedio (más balanceado)
    elif metodo == 'promedio':
        maxWidth = int((widthA + widthB) / 2)
        maxHeight = int((heightA + heightB) / 2)
    
    # SOLUCIÓN 3: Método original (puede causar aplastamiento)
    else:
        maxWidth = max(int(widthA), int(widthB))
        maxHeight = max(int(heightA), int(heightB))

    # Definir puntos de destino
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # Calcular matriz de homografía y aplicar transformación
    M = cv2.getPerspectiveTransform(esquinas, dst)
    warped = cv2.warpPerspective(imagen, M, (maxWidth, maxHeight))

    return warped


def transformar_con_dimensiones(imagen, esquinas, ancho, alto):
    """
    Versión con dimensiones fijas - útil para normalizar todas las imágenes.
    Ejemplo: A4 a 300 DPI = 2480 x 3508 píxeles
    
    Args:
        imagen: Array numpy de la imagen BGR
        esquinas: Array de forma (4, 2) con coordenadas ordenadas
        ancho: Ancho deseado para la imagen de salida
        alto: Alto deseado para la imagen de salida

    Returns:
        imagen_corregida: Imagen con dimensiones especificadas
    """
    dst = np.array([
        [0, 0],
        [ancho - 1, 0],
        [ancho - 1, alto - 1],
        [0, alto - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(esquinas, dst)
    warped = cv2.warpPerspective(imagen, M, (ancho, alto))

    return warped


# Ejemplo de uso:
if __name__ == "__main__":
    # imagen = cv2.imread('documento.jpg')
    # esquinas = detectar_esquinas_hoja(imagen)
    
    # Opción 1: Usar ratio de A4 (RECOMENDADO)
    # imagen_corregida = transformar_perspectiva(imagen, esquinas, tipo_documento='A4', metodo='ratio')
    
    # Opción 2: Usar promedio de medidas
    # imagen_corregida = transformar_perspectiva(imagen, esquinas, metodo='promedio')
    
    # Opción 3: Dimensiones fijas (para datasets)
    # imagen_corregida = transformar_con_dimensiones(imagen, esquinas, 2480, 3508)
    
    pass