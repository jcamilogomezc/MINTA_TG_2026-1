# Sistema de Transcripción Automática de Braille a Texto en Español

**Trabajo de Grado — Maestría en Inteligencia Artificial (MINTA)**  
Pontificia Universidad Javeriana · 2026  
Autor: Juan Camilo Gómez Cano

---

## Descripción

Este repositorio contiene el sistema completo para **transcribir automáticamente páginas Braille a texto en español**, a partir de fotografías tomadas con un teléfono móvil. El pipeline combina visión por computadora clásica, redes neuronales de segmentación semántica y algoritmos geométricos para:

1. Rectificar la imagen de la hoja Braille.
2. Detectar puntos realzados (*punto braille*) y huecos dejados en el reverso (*hueco braille*) mediante una red **SmallUNet** multiescala.
3. Reconstruir la cuadrícula de celdas Braille y transcribirla a texto en español (Grado 1).
4. Sintetizar el texto resultante en audio (TTS opcional).

El sistema aborda principalmente el **Caso B**: páginas donde los puntos de una cara son visibles como huecos en el reverso, lo que requiere diferenciar ambas clases simultáneamente.

---

## Estructura del Repositorio

```
MINTA_TG_2026-1/
│
├── 0. Initial Scripts/          # Prototipos exploratorios (no usados en producción)
│   ├── Canny_Polydp/            # Detección de esquinas con Canny + approxPolyDP
│   ├── Filters/                 # Preprocesamiento Braille (CLAHE, black-hat, binarización)
│   └── SAM2_Polydp/             # Segmentación con Meta SAM 2 (requiere checkpoints externos)
│
├── 1. Web Service/              # App de captura móvil (React + FastAPI, Dockerizada)
│   └── camera-upload-project/
│       ├── backend/             # FastAPI: endpoint /upload
│       ├── frontend/            # React 18 + Vite
│       └── docker-compose.yml
│
├── 2. Dots Detector/            # Módulo principal: rectificación + segmentación
│   ├── database/                # Conversión HEIC→JPEG y rectificación por lotes
│   │   ├── convert-jpeg.py
│   │   ├── batch_process_imgs.py
│   │   └── sheet_processor.py
│   └── dots/                    # Pipeline ML completo
│       ├── src/                 # Scripts numerados (01_…09_) + módulos compartidos
│       ├── imgs_rectified/      # Páginas rectificadas usadas para entrenamiento
│       ├── tiles/               # Teselas multiscala, anotaciones y máscaras
│       ├── splits/              # Particiones train/val/test por nivel de zoom
│       ├── models/              # Checkpoints entrenados (run_001, run_002)
│       ├── inference_runs/      # Resultados de inferencia por imagen
│       └── evaluation_runs/     # Métricas de evaluación de modelos
│
├── 3. Transcriptor/             # Transcripción Braille → texto español
│   ├── src/
│   │   ├── transcribe.py        # Pipeline de transcripción principal
│   │   └── braille_ocr_pipeline.py  # Pipeline alternativo (solo puntos realzados)
│   ├── dots/                    # CSVs de entrada (salida del detector)
│   └── output/                  # Resultados de transcripción
│
├── 4. TTS/                      # Síntesis de voz (texto → MP3)
│   └── src/synthesize.py
│
├── 5. LaTex/                    # Documento de tesis en formato IEEE
└── 6. Presentation/             # Presentación en Reveal.js
```

---

## Pipeline Completo

```
Fotografía (HEIC/JPEG)
        │
        ▼
[1] Conversión de formato
    convert-jpeg.py
        │
        ▼
[2] Rectificación de hoja
    batch_process_imgs.py + sheet_processor.py
        │  Detección de cuadrilátero (máscara de papel + fallback Canny)
        │  Transformación de perspectiva → *_final.jpeg
        ▼
[3] Generación de teselas multiscala   ←── (solo entrenamiento)
    01_make_tiles.py
        │  Niveles z0 (256px), z1 (512px→256), z2 (1024px→256)
        ▼
[4] Anotación manual + generación de máscaras   ←── (solo entrenamiento)
    AnyLabeling → 03_anylabeling_to_masks.py
        │  Clases: background (0), punto_braille (1), hueco_braille (2)
        ▼
[5] Entrenamiento SmallUNet
    04_train_unet.py (multiclase) / 04_train_unet_punto.py (binario)
        │  Guarda: models/run_XXX/{z0,z1,z2}/braille_unet_best.pt
        ▼
[6] Inferencia multiscala
    08_predict.py -m run_002 -z z0 -i imagen_final.jpeg
        │  Predicción por tesela → probabilidades → votación suave → centroides
        │  Salida: inference_runs/<imagen>/points/<imagen>_points_z0.csv
        ▼
[7] Transcripción Braille → Español
    transcribe.py <csv_path>
        │  Filtrado, deduplicación, estimación de cuadrícula, mapeo a caracteres
        │  Salida: output/<nombre>/transcription.txt
        ▼
[8] Síntesis de voz (opcional)
    synthesize.py transcription.txt
        │  Voz: es-MX-DaliaNeural (edge-tts)
        └─▶ output/<nombre>.mp3
```

---

## Módulos en Detalle

### `2. Dots Detector/database/` — Rectificación

| Script | Descripción |
|--------|-------------|
| `convert-jpeg.py` | Convierte imágenes HEIC a JPEG usando `pillow-heif`. |
| `batch_process_imgs.py` | Procesa por lotes: detecta la hoja, aplica perspectiva, guarda `*_final.jpeg`. |
| `sheet_processor.py` | Biblioteca con `procesar_una_imagen()`, `encontrar_cuadrilatero_hoja()`, `transformar_perspectiva()`. |

**Uso de rectificación:**
```bash
python "2. Dots Detector/database/batch_process_imgs.py" \
    --input-dir imgs_jpeg/ \
    --output-dir imgs/ \
    --altura-deteccion 1200 \
    --debug
```

---

### `2. Dots Detector/dots/src/` — Pipeline ML

| Script | Propósito |
|--------|-----------|
| `01_make_tiles.py` | Divide páginas rectificadas en teselas multiscala. |
| `02_split_tiles.py` | Partición train/val/test por página (80/20, luego 75/25). |
| `03_anylabeling_to_masks.py` | Convierte anotaciones JSON de AnyLabeling a máscaras PNG. |
| `04_train_unet.py` | Entrena SmallUNet multiclase (3 clases: bg, punto, hueco). |
| `04_train_unet_punto.py` | Entrena SmallUNet binario (solo punto_braille), fijo en `run_001`. |
| `08_predict.py` | **Inferencia en producción**: multiscala + votación suave. |
| `09_evaluate_models.py` | Evalúa todas las combinaciones de zoom en la página de prueba. |
| `07_export_onnx.py` | Exporta modelo binario a ONNX (prototipo). |

**Módulos compartidos:**

| Módulo | Contenido |
|--------|-----------|
| `multiscale.py` | Configuración de niveles de zoom, extracción de teselas, fusión de probabilidades. |
| `model_unet_small.py` | Arquitectura `SmallUNet`. |
| `dataset.py` | `BrailleSegDataset` (PyTorch). |
| `losses.py` | `MultiClassCELoss` (entropía cruzada ponderada). |
| `eval_metrics.py` | Accuracy, Precision, Recall, F1 por clase. |
| `utils.py` | I/O con rutas Unicode, overlays de visualización, componentes conexas → DataFrame. |

**Inferencia:**
```bash
python "2. Dots Detector/dots/src/08_predict.py" \
    -m run_002 \
    -z z0 \
    -i "ruta/a/IMG_XXXX_final.jpeg"
# Con múltiples niveles de zoom (votación):
python ... -m run_002 -z z0 z1 z2 -i imagen.jpeg
# Listar modelos disponibles:
python ... --list-models
```

**Evaluación:**
```bash
python "2. Dots Detector/dots/src/09_evaluate_models.py" \
    -m run_002 \
    --page-id IMG_0575_final \
    --split test
```

---

### `3. Transcriptor/src/` — Transcripción Braille

| Script | Descripción |
|--------|-------------|
| `transcribe.py` | Pipeline principal: filtra falsos positivos, deduplica, resuelve conflictos punto/hueco, estima cuadrícula con RANSAC, mapea a caracteres del español Grado 1. |
| `braille_ocr_pipeline.py` | Pipeline alternativo más simple (solo puntos realzados, corrección de rotación). |

**Uso:**
```bash
python "3. Transcriptor/src/transcribe.py" \
    "2. Dots Detector/dots/inference_runs/IMG_XXXX_final/points/IMG_XXXX_final_points_z0.csv" \
    --out-dir "3. Transcriptor/output/"
```

**Salidas por ejecución** en `output/<nombre>/`:
- `transcription.txt` — texto transcrito
- `braille_cells.csv` — tabla de celdas detectadas
- `points_clean.csv`, `points_removed_*.csv` — puntos filtrados
- `transcription_plot.png` — visualización de la cuadrícula
- `report.json` — estadísticas de la ejecución

---

### `4. TTS/src/synthesize.py` — Síntesis de Voz

```bash
python "4. TTS/src/synthesize.py" transcription.txt \
    --out output/resultado.mp3 \
    --voice es-MX-DaliaNeural
# Listar voces disponibles:
python "4. TTS/src/synthesize.py" --list-voices
```

---

### `1. Web Service/` — Captura Móvil

Aplicación independiente (Docker) para capturar imágenes desde un móvil y subirlas al servidor. Actualmente no está integrada con el pipeline principal.

```bash
cd "1. Web Service/camera-upload-project"
docker-compose up
# Frontend: http://localhost:3000
# Backend:  http://localhost:8000
```

Ver `1. Web Service/camera-upload-project/README.md` para instrucciones detalladas con ngrok.

---

## Arquitectura del Modelo: SmallUNet

```
Entrada: tensor [B, 1, 256, 256] (escala de grises)

Encoder:
  Conv 3×3 (32) → Conv 3×3 (32) → MaxPool 2×2
  Conv 3×3 (64) → Conv 3×3 (64) → MaxPool 2×2
  Conv 3×3 (128) → Conv 3×3 (128) → MaxPool 2×2

Bottleneck:
  Conv 3×3 (256) → Conv 3×3 (256)

Decoder (con skip connections):
  UpConv + Cat → Conv 3×3 (128) → Conv 3×3 (128)
  UpConv + Cat → Conv 3×3 (64)  → Conv 3×3 (64)
  UpConv + Cat → Conv 3×3 (32)  → Conv 3×3 (32)

Salida: Conv 1×1 → [B, num_classes, 256, 256]
```

**Hiperparámetros de entrenamiento:**

| Parámetro | Valor |
|-----------|-------|
| Optimizador | AdamW |
| Tasa de aprendizaje | 1e-3 |
| Épocas | 50 |
| Batch size | 16 |
| Pérdida | Entropía cruzada ponderada `[1, 3, 3]` |
| Checkpoint | Menor pérdida en validación |

**Niveles de zoom multiscala:**

| Nivel | Recorte original | Tamaño al modelo | Stride |
|-------|-----------------|-----------------|--------|
| z0 | 256 × 256 px | 256 × 256 | 192 px |
| z1 | 512 × 512 px | 256 × 256 | 384 px |
| z2 | 1024 × 1024 px | 256 × 256 | 768 px |

---

## Dataset

- **Páginas capturadas:** 233 fotografías de páginas Braille (teléfono móvil).
- **Páginas anotadas (para ML):** 3 páginas con anotaciones manuales en AnyLabeling.
  - `IMG_0576_final` → Entrenamiento (240 teselas z0)
  - `IMG_0577_final` → Validación (240 teselas z0)
  - `IMG_0575_final` → Prueba (288 teselas z0)
- **Instancias etiquetadas:** ~8,843 puntos/huecos en el subconjunto anotado.
- **Herramienta de anotación:** [AnyLabeling](https://github.com/vietanhdev/anylabeling) (etiquetado de puntos).

**Partición por página** (no por tesela, para evitar data leakage):

```
Train: IMG_0576_final
Val:   IMG_0577_final
Test:  IMG_0575_final
```

---

## Resultados de Evaluación

Evaluados sobre `IMG_0575_final` (página de prueba), región de píxeles etiquetados:

### run_002 — Multiclase (punto + hueco)

| Combinación zoom | Accuracy | Precision | Recall | F1 macro |
|-----------------|----------|-----------|--------|----------|
| z0 | 0.575 | 0.748 | 0.645 | **0.652** |
| z0 + z1 | 0.159 | 0.946 | 0.280 | 0.400 |
| z0 + z2 | 0.336 | 0.861 | 0.399 | 0.529 |

### run_001 — Binario (solo punto)

| Combinación zoom | F1 (región etiquetada) |
|-----------------|----------------------|
| z0 | 0.602 |
| z0 + z1 | **0.652** |

> El sistema se enfoca en el **Caso B** (puntos visibles en ambas caras), que es el más desafiante. El Caso A (hoja con puntos solo en una cara) logra mayor precisión.

---

## Instalación

### Requisitos comunes
- Python 3.9+
- CUDA (opcional, para entrenamiento en GPU)

### Módulo de detección de puntos
```bash
cd "2. Dots Detector/dots"
pip install -r requirements.txt
# requirements.txt incluye:
# opencv-python, numpy, pandas, scikit-learn, torch, torchvision, onnx
```

### Módulo TTS
```bash
cd "4. TTS"
pip install -r requirements.txt
# requirements.txt incluye:
# edge-tts
```

### Módulo transcriptor (sin requirements.txt propio)
```bash
pip install numpy pandas scikit-learn matplotlib
```

### Conversión HEIC (opcional)
```bash
pip install pillow-heif
```

### Web Service
```bash
cd "1. Web Service/camera-upload-project"
docker-compose up
```

---

## Uso Rápido (End-to-End)

```bash
# 1. (Opcional) Convertir HEIC a JPEG
python "2. Dots Detector/database/convert-jpeg.py"

# 2. Rectificar imagen
python "2. Dots Detector/database/batch_process_imgs.py" \
    --input-dir "2. Dots Detector/database/imgs_jpeg/" \
    --output-dir "2. Dots Detector/database/imgs/"

# 3. Copiar imagen rectificada al directorio del detector
cp "2. Dots Detector/database/imgs/IMG_XXXX_final.jpeg" \
   "2. Dots Detector/dots/imgs_rectified/"

# 4. Inferencia (detectar puntos y huecos)
python "2. Dots Detector/dots/src/08_predict.py" \
    -m run_002 -z z0 \
    -i "2. Dots Detector/dots/imgs_rectified/IMG_XXXX_final.jpeg"

# 5. Transcripción Braille → Español
python "3. Transcriptor/src/transcribe.py" \
    "2. Dots Detector/dots/inference_runs/IMG_XXXX_final/points/IMG_XXXX_final_points_z0.csv"

# 6. (Opcional) Síntesis de voz
python "4. TTS/src/synthesize.py" \
    "3. Transcriptor/output/IMG_XXXX_final_points_z0/transcription.txt"
```

---

## Tecnologías Utilizadas

| Tecnología | Uso |
|------------|-----|
| Python 3.9+ | Lenguaje principal |
| PyTorch + torchvision | Entrenamiento e inferencia SmallUNet |
| OpenCV | Rectificación, preprocesamiento, visualización |
| NumPy / Pandas | Procesamiento de datos |
| scikit-learn | RANSAC, métricas, preprocesamiento |
| Matplotlib | Visualización de resultados |
| edge-tts | Síntesis de voz en español |
| AnyLabeling | Herramienta de anotación de puntos |
| React 18 + Vite | Frontend de captura móvil |
| FastAPI + Uvicorn | Backend de captura |
| Docker / docker-compose | Despliegue del servicio web |
| Reveal.js | Presentación de resultados |
| LaTeX (IEEE) | Documento de tesis |

---

## Estructura de Salidas

### Inferencia (`inference_runs/<imagen>/`)
```
inference_runs/
└── IMG_XXXX_final/
    ├── merged/
    │   └── IMG_XXXX_final_pred_mask_voted_z0_z1_z2.png
    ├── overlays/
    │   ├── IMG_XXXX_final_overlay_mask_z0.png
    │   └── IMG_XXXX_final_overlay_points_z0.png
    ├── points/
    │   └── IMG_XXXX_final_points_z0.csv   ← entrada al transcriptor
    └── z0/
        ├── tiles/
        └── pred_probs/
```

### Transcripción (`output/<nombre>/`)
```
output/
└── IMG_XXXX_final_points_z0/
    ├── transcription.txt                  ← texto final
    ├── braille_cells.csv
    ├── points_clean.csv
    ├── points_removed_false_positive.csv
    ├── points_removed_duplicate.csv
    ├── transcription_plot.png
    └── report.json
```

---

## Casos de Uso Cubiertos

| Caso | Descripción | Estado |
|------|-------------|--------|
| **Caso A** | Hoja Braille con puntos en una sola cara, fondo blanco | ✅ Funcional |
| **Caso B** | Hoja Braille con puntos en ambas caras (huecos visibles en el reverso) | ✅ Funcional (F1 ≈ 0.65) |
| **Caso C** | Braille combinado con texto impreso en tinta | ⬜ Fuera del alcance |

---

## Limitaciones Conocidas

- El dataset de entrenamiento es reducido (3 páginas anotadas); mayor variedad mejoraría la generalización.
- La transcripción del Caso B aún presenta errores en páginas con alta densidad de huecos.
- El servicio web de captura (`1. Web Service/`) no está integrado al pipeline principal.
- Los scripts no tienen un orquestador unificado; cada etapa se ejecuta manualmente.
- SAM 2 (en `0. Initial Scripts/`) requiere descargar checkpoints externos (~2 GB).

---

## Documentación Adicional

- **Tesis completa:** `5. LaTex/Sistema_transcripcion_automatica_Braille_a_texto_espanol.pdf`
- **Presentación:** `6. Presentation/index.html` (abrir en navegador)
- **Web Service:** `1. Web Service/camera-upload-project/README.md`

---

## Licencia

Trabajo académico — Pontificia Universidad Javeriana, 2026.  
Este proyecto está bajo la licencia GNU General Public License v3.0 (GPL-3.0).