"""Métricas sobre el Test Set aislado — Integrante 3.

Implementadas con NumPy (sin scikit-learn) para que cada fórmula sea visible:
  * Clasificación: accuracy, precisión / recall / F1 por clase y macro, matriz de confusión,
    accuracy top-k (con 5 clases o más) y AUC ROC macro uno-contra-resto.
  * Regresión: MAE, RMSE, R², error mediano y sesgo, en las unidades originales del objetivo.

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


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Fracción de ejemplos cuya clase real está entre las ``k`` más probables."""
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba)
    if len(y_true) == 0:
        return 0.0
    top = np.argsort(-proba, axis=1)[:, :k]
    return float((top == y_true[:, None]).any(axis=1).mean())


def roc_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC ROC = probabilidad de que un positivo al azar tenga más puntaje que un negativo al azar.

    Se calcula con rangos (estadístico de Mann-Whitney); los empates cuentan 1/2. NaN si falta
    alguna de las dos clases.
    """
    y_true = np.asarray(y_true).ravel().astype(bool)
    score = np.asarray(score, dtype=float).ravel()
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_scores = score[order]
    i = 0
    while i < len(score):  # rango promedio para los empates
        j = i
        while j + 1 < len(score) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_auc_macro(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Promedio del AUC uno-contra-resto de las clases presentes en Test."""
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba)
    aucs = [roc_auc_binary(y_true == c, proba[:, c]) for c in range(proba.shape[1])]
    aucs = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    """Calcula accuracy, macro-F1, precisión, recall, matriz de confusión y ROC-AUC macro."""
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
    proba = np.asarray(proba)
    extra: dict[str, float] = {"auc_macro": roc_auc_macro(y_true, proba)}
    if k >= 5:  # con pocas clases el top-k es casi siempre 1 y no informa
        extra["top3_accuracy"] = top_k_accuracy(y_true, proba, 3)
    return {
        **extra,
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
    """Calcula MAE, RMSE, R², error mediano absoluto y sesgo medio en Test."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_pred - y_true
    ss_res = float((err**2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "error_mediano": float(np.median(np.abs(err))) if len(err) else 0.0,
        "sesgo": float(err.mean()) if len(err) else 0.0,  # > 0: el modelo sobreestima en promedio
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


PERCENT_METRICS = frozenset({"accuracy", "top3_accuracy"})


def format_metric(name: str, value: Any) -> str:
    """Formatea una métrica para la UI (accuracy/top-k en %, el resto con 4 decimales)."""
    if value is None:
        return "—"
    val = float(value)
    if np.isnan(val):
        return "—"
    if str(name).lower() in PERCENT_METRICS:
        return f"{val * 100:.1f}%"
    return f"{val:.4f}"


def summary_rows(res: dict[str, Any], task: str) -> pd.DataFrame:
    """Tabla compacta de métricas para mostrar en la UI."""
    if task == "classification":
        keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro", "top3_accuracy"]
    else:
        keys = ["mae", "rmse", "r2", "error_mediano", "sesgo"]
    keys = [k for k in keys if k in res and not (isinstance(res[k], float) and np.isnan(res[k]))]
    return pd.DataFrame(
        {
            "métrica": keys + ["n_test"],
            "valor": [format_metric(k, res[k]) for k in keys] + [str(int(res["n_test"]))],
        }
    )
