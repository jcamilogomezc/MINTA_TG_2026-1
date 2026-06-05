"""Métricas de segmentación: accuracy, precision, recall, f1."""

import numpy as np

MULTICLASS_NAMES = ["background", "punto_braille", "hueco_braille"]
PUNTO_ONLY_NAMES = ["background", "punto_braille"]

# Compatibilidad con imports existentes.
CLASS_NAMES = MULTICLASS_NAMES
FOREGROUND_CLASSES = [1, 2]
FOREGROUND_CLASSES_PUNTO_ONLY = [1]
REPORT_METRICS = ["accuracy", "precision", "recall", "f1"]


def get_eval_profile(label_mode="multiclass", num_classes=None, class_names=None):
    """Perfil de evaluación según tipo de modelo."""
    if label_mode == "punto_only" or num_classes == 2:
        names = list(class_names) if class_names else PUNTO_ONLY_NAMES
        return {
            "label_mode": "punto_only",
            "num_classes": 2,
            "class_names": names,
            "foreground_classes": [1],
        }

    names = list(class_names) if class_names else MULTICLASS_NAMES
    return {
        "label_mode": "multiclass",
        "num_classes": 3,
        "class_names": names,
        "foreground_classes": [1, 2],
    }


def remap_gt_punto_only(gt_mask):
    """Alinea GT multiclase con entrenamiento binario (solo punto_braille)."""
    return np.where(gt_mask == 1, 1, 0).astype(np.uint8)


def _safe_div(num, den):
    return float(num / den) if den > 0 else 0.0


def confusion_matrix(pred, gt, num_classes, eval_mask=None):
    if eval_mask is not None:
        pred = pred[eval_mask]
        gt = gt[eval_mask]

    flat_pred = pred.ravel().astype(np.int64)
    flat_gt = gt.ravel().astype(np.int64)
    valid = (
        (flat_gt >= 0)
        & (flat_gt < num_classes)
        & (flat_pred >= 0)
        & (flat_pred < num_classes)
    )
    idx = flat_gt[valid] * num_classes + flat_pred[valid]
    bincount = np.bincount(idx, minlength=num_classes * num_classes)
    return bincount.reshape(num_classes, num_classes)


def metrics_from_confusion(cm, class_names=None, foreground_classes=None):
    num_classes = cm.shape[0]
    names = class_names or (MULTICLASS_NAMES if num_classes > 2 else PUNTO_ONLY_NAMES)
    fg_ids = foreground_classes
    if fg_ids is None:
        fg_ids = FOREGROUND_CLASSES if num_classes > 2 else FOREGROUND_CLASSES_PUNTO_ONLY

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = _safe_div(correct, total)

    per_class = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        per_class.append(
            {
                "class_id": c,
                "class_name": names[c] if c < len(names) else str(c),
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support_gt_pixels": int(cm[c, :].sum()),
            }
        )

    fg = [per_class[c] for c in fg_ids if c < len(per_class)]
    summary = {
        "accuracy": accuracy,
        "precision": float(np.mean([x["precision"] for x in fg])) if fg else 0.0,
        "recall": float(np.mean([x["recall"] for x in fg])) if fg else 0.0,
        "f1": float(np.mean([x["f1"] for x in fg])) if fg else 0.0,
        "total_pixels": total,
    }
    return summary, per_class


def compute_segmentation_metrics(
    pred_mask,
    gt_mask,
    num_classes=3,
    eval_mask=None,
    class_names=None,
    foreground_classes=None,
):
    cm = confusion_matrix(pred_mask, gt_mask, num_classes, eval_mask=eval_mask)
    summary, per_class = metrics_from_confusion(
        cm,
        class_names=class_names,
        foreground_classes=foreground_classes,
    )
    return {
        "summary": summary,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def metrics_to_dataframes(combo_name, metrics_dict, eval_region):
    summary = metrics_dict["summary"].copy()
    summary["combination"] = combo_name
    summary["eval_region"] = eval_region

    per_class_rows = []
    for row in metrics_dict["per_class"]:
        item = {
            k: row[k]
            for k in [
                "class_id",
                "class_name",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "support_gt_pixels",
            ]
        }
        item["combination"] = combo_name
        item["eval_region"] = eval_region
        per_class_rows.append(item)

    return summary, per_class_rows
