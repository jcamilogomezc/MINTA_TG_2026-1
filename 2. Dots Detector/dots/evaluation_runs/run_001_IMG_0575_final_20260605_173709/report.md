# Evaluación multiescala — informe

- Fecha: 2026-06-05 17:37
- Run de modelos: `run_001`
- Modo de evaluación: `punto_only` (2 clases)
- Clases: background, punto_braille
- Página evaluada: `IMG_0575_final` (split `test`)
- Tiles test en página: 288 (con anotación: 185)

> La página de test no se usó en entrenamiento (train=IMG_0576, val=IMG_0577, test=IMG_0575).

## Mejor combinación (F1 macro foreground, región anotada)

- **z0+z1**
- Accuracy: 0.9268
- Precision: 0.8869
- Recall: 0.5149
- F1: 0.6516

## Métricas reportadas

- **Accuracy**: exactitud por píxel
- **Precision / Recall / F1**: promedio macro sobre punto_braille

## Archivos generados

- `metrics_summary.csv`
- `metrics_per_class.csv`
- `comparison_metrics.png`
- `metrics_per_class.png`
- `metrics_heatmap.png`
- `confusion_<combo>.png` / `confusion_<combo>_normalized.png`
- `confusion_<combo>.csv`
- `metrics_from_cm_<combo>.png` — precision/recall/f1 por clase
- `confusion_matrices_all.png` — panel comparativo
- `overlay_<combo>.png`
- `pred_mask_<combo>_color.png`
