import numpy as np
import cv2

def detectar_esquinas_hoja(imagen_path, mostrar_pasos=False):
    """
    Detecta las 4 esquinas de una hoja blanca sobre fondo oscuro.
    
    Args:
        imagen_path: Ruta de la imagen o array numpy de la imagen
        mostrar_pasos: Si True, retorna también imágenes intermedias
    
    Returns:
        esquinas: Array de forma (4, 2) con las coordenadas [x, y] de las 4 esquinas
                 ordenadas en sentido horario desde arriba-izquierda
        (opcional) diccionario con pasos intermedios si mostrar_pasos=True
    """
    
    # Cargar imagen
    if isinstance(imagen_path, str):
        img_array = np.fromfile(imagen_path, dtype=np.uint8)
        imagen = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    else:
        imagen = imagen_path.copy()

    if imagen is None:
        raise ValueError("No se pudo cargar la imagen")
    
    # Paso 1: Convertir a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    
    # Paso 2: Aplicar desenfoque gaussiano para reducir ruido
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    
    # Paso 3: Binarización con Otsu (opcional pero mejora resultados)
    _, binaria = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Paso 4: Detección de bordes con Canny
    bordes = cv2.Canny(binaria, 50, 150)
    
    # Paso 5: Dilatación para cerrar huecos en los bordes
    kernel = np.ones((5, 5), np.uint8)
    bordes_dilatados = cv2.dilate(bordes, kernel, iterations=1)
    
    # Paso 6: Encontrar contornos
    contornos, _ = cv2.findContours(bordes_dilatados, cv2.RETR_EXTERNAL, 
                                     cv2.CHAIN_APPROX_SIMPLE)
    
    # Paso 7: Ordenar contornos por área (el más grande será la hoja)
    contornos_ordenados = sorted(contornos, key=cv2.contourArea, reverse=True)[:5]
    
    esquinas = None
    contorno_hoja = None
    
    # Paso 8: Buscar el contorno con 4 esquinas usando approxPolyDP
    for contorno in contornos_ordenados:
        perimetro = cv2.arcLength(contorno, True)
        epsilon = 0.02 * perimetro  # 2% del perímetro
        approx = cv2.approxPolyDP(contorno, epsilon, True)
        
        if len(approx) == 4:
            esquinas = approx.reshape(4, 2)
            contorno_hoja = approx
            break
    
    if esquinas is None:
        raise ValueError("No se detectaron 4 esquinas. Ajusta los parámetros.")
    
    # Paso 9: Ordenar esquinas en sentido horario
    esquinas_ordenadas = ordenar_esquinas(esquinas)
    
    if mostrar_pasos:
        pasos = {
            'original': imagen,
            'gris': gris,
            'blur': blur,
            'binaria': binaria,
            'bordes': bordes,
            'bordes_dilatados': bordes_dilatados,
            'contorno_detectado': dibujar_contorno(imagen.copy(), contorno_hoja),
            'esquinas': esquinas_ordenadas
        }
        return esquinas_ordenadas, pasos
    
    return esquinas_ordenadas


def ordenar_esquinas(puntos):
    """Ordena 4 puntos: arriba-izq, arriba-der, abajo-der, abajo-izq"""
    puntos = puntos.astype(np.float32)
    suma = puntos.sum(axis=1)
    diff = np.diff(puntos, axis=1).flatten()
    
    arriba_izq = puntos[np.argmin(suma)]
    abajo_der = puntos[np.argmax(suma)]
    arriba_der = puntos[np.argmin(diff)]
    abajo_izq = puntos[np.argmax(diff)]
    
    return np.array([arriba_izq, arriba_der, abajo_der, abajo_izq], dtype=np.float32)


def dibujar_contorno(imagen, contorno):
    """Dibuja el contorno y las esquinas detectadas"""
    cv2.drawContours(imagen, [contorno], -1, (0, 255, 0), 3)
    for punto in contorno.reshape(-1, 2):
        cv2.circle(imagen, tuple(punto), 10, (0, 0, 255), -1)
    return imagen