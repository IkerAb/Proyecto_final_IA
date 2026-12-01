"""Métricas sobre el Test Set aislado — Integrante 3.

Implementadas con NumPy (sin scikit-learn) para que cada fórmula sea visible:
  * Clasificación: accuracy, precisión / recall / F1 por clase y macro, matriz de confusión.
  * Regresión: MAE, RMSE y R², en las unidades originales del objetivo.

El Test Set se evalúa **una sola vez**, con el modelo del mejor epoch según Validation; no
interviene ni en el Early Stopping ni en la elección de hiperparámetros.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """``cm[i, j]`` = ejemplos de clase real ``i`` predichos como ``j``."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(proba).argmax(axis=1)
    k = len(class_names)
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    real_pos = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_pos, out=np.zeros(k), where=pred_pos > 0)
    recall = np.divide(tp, real_pos, out=np.zeros(k), where=real_pos > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    present = real_pos > 0  # el promedio macro solo considera clases presentes en Test
    per_class = pd.DataFrame(
        {
            "clase": list(class_names),
            "precision": precision.round(4),
            "recall": recall.round(4),
            "f1": f1.round(4),
            "soporte": real_pos.astype(int),
        }
    )
    return {
        "accuracy": float(tp.sum() / max(len(y_true), 1)),
        "precision_macro": float(precision[present].mean()) if present.any() else 0.0,
        "recall_macro": float(recall[present].mean()) if present.any() else 0.0,
        "f1_macro": float(f1[present].mean()) if present.any() else 0.0,
        "n_test": int(len(y_true)),
        "confusion_matrix": cm,
        "per_class": per_class,
        "y_pred": y_pred,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_pred - y_true
    ss_res = float((err**2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "n_test": int(len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def evaluate_test(engine: Any, model: Any, bundle: Any) -> dict[str, Any]:
    """Predice sobre ``bundle.X_test`` con ``engine.predict`` y calcula las métricas de la tarea."""
    out = engine.predict(model, bundle.X_test, bundle.task)
    if bundle.task == "classification":
        res = classification_metrics(bundle.y_test, out, bundle.class_names)
        res["proba"] = np.asarray(out)
        res["headline"] = ("accuracy", res["accuracy"])
        return res
    res = regression_metrics(bundle.inverse_target(bundle.y_test), bundle.inverse_target(out))
    res["headline"] = ("rmse", res["rmse"])
    return res


def confusion_frame(cm: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    """Matriz de confusión como tabla con etiquetas (filas = real, columnas = predicho)."""
    names = [str(c) for c in class_names]
    df = pd.DataFrame(cm, columns=[f"pred {c}" for c in names])
    df.insert(0, "real \\ pred", names)
    return df


def summary_rows(res: dict[str, Any], task: str) -> pd.DataFrame:
    """Tabla compacta de métricas para mostrar en la UI."""
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"] if task == "classification" else ["mae", "rmse", "r2"]
    return pd.DataFrame({"métrica": keys + ["n_test"], "valor": [round(res[k], 4) for k in keys] + [res["n_test"]]})
