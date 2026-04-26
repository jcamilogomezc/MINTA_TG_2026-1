import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

def procesar_braille(archivo_csv):
    # 1. Cargar y limpiar datos
    df = pd.read_csv(archivo_csv)
    # Filtro de ruido basado en el área media
    df = df[df['area'] > df['area'].median() * 0.5].copy()

    # 2. Agrupar puntos en FILAS y COLUMNAS físicas
    # Usamos un margen (eps) para absorber pequeñas inclinaciones
    clustering_y = DBSCAN(eps=15, min_samples=1).fit(df[['cy']])
    df['fila_puntos'] = clustering_y.labels_
    
    # Ordenar las filas de arriba hacia abajo
    orden_filas = df.groupby('fila_puntos')['cy'].mean().sort_values().index
    mapeo_filas = {old_id: new_id for new_id, old_id in enumerate(orden_filas)}
    df['fila_idx'] = df['fila_puntos'].map(mapeo_filas)

    # 3. Agrupar filas de puntos en "Líneas de Texto Braille"
    # Cada carácter Braille tiene 3 puntos de alto. 
    df['linea_texto'] = df['fila_idx'] // 3

    # 4. Diccionario de traducción (Braille Iberoamericano)
    # Representación binaria de los 6 puntos: (1,2,3,4,5,6)
    traduccion = {
        (1,): 'a', (1, 2): 'b', (1, 4): 'c', (1, 4, 5): 'd', (1, 5): 'e',
        (1, 2, 4): 'f', (1, 2, 4, 5): 'g', (1, 2, 5): 'h', (2, 4): 'i', (2, 4, 5): 'j',
        (1, 3): 'k', (1, 2, 3): 'l', (1, 3, 4): 'm', (1, 3, 4, 5): 'n', (1, 3, 5): 'o',
        (1, 2, 3, 4): 'p', (1, 2, 3, 4, 5): 'q', (1, 2, 3, 5): 'r', (2, 3, 4): 's', (2, 3, 4, 5): 't',
        (1, 3, 6): 'u', (1, 2, 3, 6): 'v', (2, 4, 5, 6): 'w', (1, 3, 4, 6): 'x', (1, 3, 4, 5, 6): 'y',
        (1, 3, 5, 6): 'z', (2,): ',', (2, 3): ';', (2, 5): ':', (2, 5, 6): '?', (2, 3, 5, 6): '!',
        (3, 6): '-', (3, 4, 5, 6): 'num' # Indicador de número
    }

    texto_completo = []

    # 5. Procesar cada línea de texto detectada
    for linea_id in sorted(df['linea_texto'].unique()):
        df_linea = df[df['linea_texto'] == linea_id].copy()
        
        # Agrupar puntos en columnas de cajetines (cada cajetín tiene 2 puntos de ancho)
        # Aproximadamente 40-60 píxeles entre columnas de un mismo cajetín
        clustering_x = DBSCAN(eps=30, min_samples=1).fit(df_linea[['cx']])
        df_linea['col_puntos'] = clustering_x.labels_
        
        # Ordenar columnas de izquierda a derecha
        orden_cols = df_linea.groupby('col_puntos')['cx'].mean().sort_values().index
        mapeo_cols = {old_id: new_id for new_id, old_id in enumerate(orden_cols)}
        df_linea['col_idx'] = df_linea['col_puntos'].map(mapeo_cols)
        
        # Identificar a qué cajetín pertenece cada punto (col_idx // 2)
        df_linea['cajetin_id'] = df_linea['col_idx'] // 2
        
        linea_actual = ""
        max_cajetin = int(df_linea['cajetin_id'].max())

        for c_id in range(max_cajetin + 1):
            puntos_cajetin = df_linea[df_linea['cajetin_id'] == c_id]
            
            if puntos_cajetin.empty:
                linea_actual += " "
                continue
                
            # Determinar qué posiciones (1-6) están activas
            patron = []
            for _, p in puntos_cajetin.iterrows():
                # Posición horizontal (0 o 1) y vertical (0, 1 o 2) dentro del cajetín
                pos_h = int(p['col_idx'] % 2) # 0=izq, 1=der
                pos_v = int(p['fila_idx'] % 3) # 0=sup, 1=med, 2=inf
                
                # Mapeo a estándar Braille (1-6)
                mapa_pos = {
                    (0,0): 1, (0,1): 2, (0,2): 3,
                    (1,0): 4, (1,1): 5, (1,2): 6
                }
                patron.append(mapa_pos[(pos_h, pos_v)])
            
            caracter = traduccion.get(tuple(sorted(set(patron))), '?')
            linea_actual += caracter
            
        texto_completo.append(linea_actual)

    return "\n".join(texto_completo)

if __name__ == "__main__":
    # Asegúrate de usar la 'r' antes de la ruta
    ruta = r'3. Transcriptor\gemini-code-1777053706978.csv'
    try:
        resultado = procesar_braille(ruta)
        print("\n--- TRANSCRIPCIÓN RESULTANTE ---")
        print(resultado)
    except Exception as e:
        print(f"Error al procesar: {e}")