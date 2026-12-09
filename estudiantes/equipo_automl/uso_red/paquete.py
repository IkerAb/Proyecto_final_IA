"""Paquete del modelo: ``modelo.pt`` + ``ficha.json`` en un solo ``.zip``.

El checkpoint del motor guarda la red y el preprocesador, pero no basta para usar el modelo en
otra sesión: no dice cuál era el objetivo, qué rangos se vieron en Train ni qué tan bien le fue
en Test. La **ficha** guarda eso, sin tocar el formato del checkpoint (es el contrato de
``trainer_engine``)::

    {
      "version": 1, "creado": "2026-12-03T10:00:00", "nombre": "Iris",
      "tipo": "tabular" | "image", "tarea": "classification" | "regression",
      "objetivo": "species", "clases": ["setosa", ...] | null,
      "entradas": [                                   # solo tabular, en el orden del CSV
        {"nombre": "sepal_length", "tipo": "numerica", "entero": false,
         "min": 4.3, "max": 7.9, "p05": 4.6, "p95": 7.2, "mediana": 5.8, "relleno": 5.8},
        {"nombre": "color", "tipo": "categoria", "categorias": ["azul", "rojo"], "relleno": "rojo"},
        {"nombre": "fecha", "tipo": "fecha", "anio_min": 2019, "anio_max": 2024}
      ],
      "imagen": {"tamano": 28, "modo": "L", "canales": 1} | null,
      "descartadas": {"id": "parece un identificador ..."},
      "metricas_test": {"principal": ["accuracy", 0.93], "n_test": 15, ...} | null,
      "error_tipico": {"mae": 0.4, "p50": 0.3, "p80": 0.6, "p90": 0.8, "n_test": 160} | null,
      "entrenamiento": {"filas_train": 120, "particiones": {...}, "mejor_epoca": 18, ...}
    }

Los rangos salen de las filas de Train (ya imputadas y, si se pidió, recortadas). Las métricas
de Test solo se **reportan**: no deciden nada.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import data_manager as dm
import metrics

FICHA_VERSION = 1
NOMBRE_MODELO = "modelo.pt"
NOMBRE_FICHA = "ficha.json"


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _motor(engine: Any = None) -> Any:
    if engine is not None:
        return engine
    import trainer_engine

    return trainer_engine


def _num(value: Any) -> float | None:
    """Número JSON con 6 cifras significativas; ``NaN``/infinito → ``None``."""
    v = float(value)
    if not math.isfinite(v):
        return None
    return float(f"{v:.6g}")


def _limpiar(value: Any) -> Any:
    """Convierte numpy, tuplas y NaN en tipos que ``json`` escribe sin sorpresas."""
    if isinstance(value, dict):
        return {str(k): _limpiar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_limpiar(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _num(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# Entradas que pide el modelo
# ---------------------------------------------------------------------------


def _valores_train(pre: dm.TabularPreprocessor, X_train: np.ndarray | None) -> dict[str, np.ndarray]:
    """Columnas numéricas de Train en sus unidades originales.

    El bloque escalado de ``X_train`` va primero, con las numéricas y luego las ordinales, así
    que basta deshacer el escalado (``x * escala + centro``) en esas columnas.
    """
    if X_train is None or len(X_train) == 0:
        return {}
    out = {}
    for i, col in enumerate(pre.numeric_cols_):
        out[col] = X_train[:, i].astype(float) * pre.scale_[col] + pre.center_[col]
    return out


def entradas_tabulares(pre: dm.TabularPreprocessor, X_train: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Describe cada columna cruda que pide el modelo. Sin ``X_train`` no hay rangos."""
    train = _valores_train(pre, X_train)
    entradas: list[dict[str, Any]] = []
    for col in pre.raw_input_columns:
        if col in pre.date_cols_:
            info: dict[str, Any] = {"nombre": col, "tipo": "fecha"}
            anio = pre.date_features_[col][0]
            if anio in train:
                info["anio_min"] = int(round(train[anio].min()))
                info["anio_max"] = int(round(train[anio].max()))
            entradas.append(info)
        elif col in pre.numeric_cols_:
            info = {"nombre": col, "tipo": "numerica", "relleno": _num(pre.impute_values_[col])}
            if col in train:
                v = train[col]
                # X_train es float32: deshacer el escalado deja errores de ~1e-6, de ahí la tolerancia.
                entero = bool(np.all(np.abs(v - np.round(v)) < 1e-3 * np.maximum(1.0, np.abs(v))))
                lo, p05, mediana, p95, hi = np.percentile(v, [0, 5, 50, 95, 100])
                fmt = (lambda x: int(round(x))) if entero else _num
                info.update(
                    entero=entero, min=fmt(lo), max=fmt(hi), p05=fmt(p05), p95=fmt(p95), mediana=fmt(mediana)
                )
                if entero:
                    info["relleno"] = int(round(pre.impute_values_[col]))
            if col in pre.clip_bounds_:
                info["recorte"] = [_num(b) for b in pre.clip_bounds_[col]]
            entradas.append(info)
        else:
            categorias = pre.onehot_cols_.get(col) or pre.ordinal_cols_[col]
            info = {
                "nombre": col,
                "tipo": "categoria",
                "categorias": [str(c) for c in categorias],
                "relleno": str(pre.impute_values_[col]),
            }
            if col in pre.ordinal_orders:
                info["ordenada"] = True
            entradas.append(info)
    return entradas


# ---------------------------------------------------------------------------
# Métricas de Test
# ---------------------------------------------------------------------------


def _metricas(res: dict[str, Any], task: str) -> tuple[dict, dict | None]:
    name, value = res["headline"]
    if task == "classification":
        # "predichos" distingue precision 0 (siempre se equivocó) de "nunca predijo esa clase".
        predichos = np.asarray(res["confusion_matrix"]).sum(axis=0)
        por_clase = {
            str(row["clase"]): {
                "precision": _num(row["precision"]),
                "recall": _num(row["recall"]),
                "soporte": int(row["soporte"]),
                "predichos": int(n),
            }
            for row, n in zip(res["per_class"].to_dict("records"), predichos)
        }
        keys = ("accuracy", "f1_macro", "precision_macro", "recall_macro", "auc_macro", "top3_accuracy")
        out = {k: _num(res[k]) for k in keys if k in res}
        return {"principal": [name, _num(value)], **out, "n_test": res["n_test"], "por_clase": por_clase}, None
    keys = ("mae", "rmse", "r2", "error_mediano", "sesgo")
    out = {k: _num(res[k]) for k in keys}
    err = np.abs(np.asarray(res["y_pred"], dtype=float) - np.asarray(res["y_true"], dtype=float))
    error_tipico = None
    if len(err):
        p50, p80, p90 = np.percentile(err, [50, 80, 90])
        error_tipico = {
            "mae": _num(err.mean()), "p50": _num(p50), "p80": _num(p80), "p90": _num(p90), "n_test": int(len(err)),
        }
    return {"principal": [name, _num(value)], **out, "n_test": res["n_test"]}, error_tipico


# ---------------------------------------------------------------------------
# Ficha
# ---------------------------------------------------------------------------


def columnas_transformadas(pre: dm.TabularPreprocessor) -> dict[str, list[int]]:
    """Mapa ``columna_cruda -> índices`` en el vector transformado por ``pre.transform``."""
    derived_to_raw = {d: col for col, dnames in pre.date_features_.items() for d in dnames}
    mapping: dict[str, list[int]] = {}
    idx = 0
    for col in pre.numeric_cols_:
        raw_col = derived_to_raw.get(col, col)
        mapping.setdefault(raw_col, []).append(idx)
        idx += 1
    for col in pre.ordinal_cols_:
        mapping.setdefault(col, []).append(idx)
        idx += 1
    for col, cats in pre.onehot_cols_.items():
        mapping[col] = list(range(idx, idx + len(cats)))
        idx += len(cats)
    return mapping


def _resumen_y_objetivo(
    pre: dm.TabularPreprocessor, y_train: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    n = int(mask.sum())
    if pre.task == "classification":
        clases = list(pre.classes_ or [])
        y_idx = np.asarray(y_train, dtype=int).ravel()
        dist = {
            str(c): round(float((y_idx[mask] == i).mean()), 4) if n > 0 else 0.0
            for i, c in enumerate(clases)
        }
        return {"n": n, "dist": dist}
    y_orig = np.asarray(pre.inverse_target(y_train), dtype=float).ravel()
    vals = y_orig[mask]
    if len(vals) == 0:
        return {"n": 0, "media": 0.0, "mediana": 0.0}
    return {
        "n": int(len(vals)),
        "media": round(float(vals.mean()), 4),
        "mediana": round(float(np.median(vals)), 4),
    }


def _resumen_train_tabular(
    pre: dm.TabularPreprocessor, X_train: np.ndarray | None, y_train: np.ndarray | None
) -> dict[str, Any] | None:
    if X_train is None or y_train is None or len(X_train) == 0 or len(y_train) != len(X_train):
        return None
    derived_to_raw = {d: col for col, dnames in pre.date_features_.items() for d in dnames}
    idx_map = columnas_transformadas(pre)
    res_cols: dict[str, Any] = {}

    for col, cats in pre.onehot_cols_.items():
        indices = idx_map.get(col) or []
        if not indices:
            continue
        blk = X_train[:, indices]
        valid = blk.sum(axis=1) > 0.5
        cat_idx = blk.argmax(axis=1)
        por_cat: dict[str, Any] = {}
        for j, cat in enumerate(cats[:30]):
            m = valid & (cat_idx == j)
            if int(m.sum()) > 0:
                por_cat[str(cat)] = _resumen_y_objetivo(pre, y_train, m)
        if por_cat:
            res_cols[col] = por_cat

    for col, order in pre.ordinal_cols_.items():
        indices = idx_map.get(col) or []
        if not indices:
            continue
        raw_codes = X_train[:, indices[0]].astype(float) * pre.scale_[col] + pre.center_[col]
        codes = np.rint(raw_codes).astype(int)
        por_cat = {}
        for j, cat in enumerate(order[:30]):
            m = codes == j
            if int(m.sum()) > 0:
                por_cat[str(cat)] = _resumen_y_objetivo(pre, y_train, m)
        if por_cat:
            res_cols[col] = por_cat

    for col in pre.numeric_cols_:
        if col in derived_to_raw:
            continue
        indices = idx_map.get(col) or []
        if not indices:
            continue
        vals = X_train[:, indices[0]].astype(float) * pre.scale_[col] + pre.center_[col]
        edges = np.unique(np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0]))
        if len(edges) < 2:
            continue
        bins: list[dict[str, Any]] = []
        last_i = len(edges) - 2
        for i in range(len(edges) - 1):
            a, b = float(edges[i]), float(edges[i + 1])
            m = (vals >= a) & (vals <= b if i == last_i else vals < b)
            if int(m.sum()) > 0:
                bins.append({"desde": _num(a), "hasta": _num(b), **_resumen_y_objetivo(pre, y_train, m)})
        if bins:
            res_cols[col] = bins

    all_mask = np.ones(len(X_train), dtype=bool)
    return {"global": _resumen_y_objetivo(pre, y_train, all_mask), "columnas": res_cols}


def _pred_promedio_lote(
    pre: dm.TabularPreprocessor,
    eng: Any,
    model: Any,
    X_stack: np.ndarray,
    n_grupos: int,
    n_bg: int,
    task: str,
) -> list[dict[str, Any]]:
    out = eng.predict(model, X_stack, task)
    if task == "classification":
        probs = np.asarray(out, dtype=float).reshape(n_grupos, n_bg, -1).mean(axis=1)
        clases = pre.classes_ or []
        return [
            {"dist": {str(c): round(float(probs[g, k]), 4) for k, c in enumerate(clases)}}
            for g in range(n_grupos)
        ]
    preds = np.asarray(pre.inverse_target(out), dtype=float).reshape(n_grupos, n_bg).mean(axis=1)
    return [{"media": round(float(preds[g]), 4)} for g in range(n_grupos)]


def _efecto_modelo_tabular(
    pre: dm.TabularPreprocessor, X_train: np.ndarray | None, model: Any, eng: Any, task: str
) -> dict[str, Any] | None:
    if model is None or X_train is None or len(X_train) == 0:
        return None
    try:
        n_bg = min(500, len(X_train))
        if len(X_train) > n_bg:
            rng = np.random.default_rng(42)
            bg = X_train[rng.choice(len(X_train), size=n_bg, replace=False)].copy()
        else:
            bg = X_train.copy()
        idx_map = columnas_transformadas(pre)
        derived_to_raw = {d: col for col, dnames in pre.date_features_.items() for d in dnames}
        efectos: dict[str, list[dict[str, Any]]] = {}

        for col, cats in pre.onehot_cols_.items():
            indices = idx_map.get(col) or []
            if not indices:
                continue
            cats_use = list(cats[:30])
            variantes = []
            for j in range(len(cats_use)):
                X_mod = bg.copy()
                X_mod[:, indices] = 0.0
                X_mod[:, indices[j]] = 1.0
                variantes.append(X_mod)
            proms = _pred_promedio_lote(pre, eng, model, np.vstack(variantes), len(cats_use), n_bg, task)
            efectos[col] = [{"valor": str(cat), **prom} for cat, prom in zip(cats_use, proms)]

        for col, order in pre.ordinal_cols_.items():
            indices = idx_map.get(col) or []
            if not indices:
                continue
            pos = indices[0]
            cats_use = list(order[:30])
            variantes = []
            for j in range(len(cats_use)):
                X_mod = bg.copy()
                X_mod[:, pos] = (float(j) - pre.center_[col]) / pre.scale_[col]
                variantes.append(X_mod)
            proms = _pred_promedio_lote(pre, eng, model, np.vstack(variantes), len(cats_use), n_bg, task)
            efectos[col] = [{"valor": str(cat), **prom} for cat, prom in zip(cats_use, proms)]

        for col in pre.numeric_cols_:
            if col in derived_to_raw:
                continue
            indices = idx_map.get(col) or []
            if not indices:
                continue
            pos = indices[0]
            vals = X_train[:, pos].astype(float) * pre.scale_[col] + pre.center_[col]
            p05, p95 = np.percentile(vals, [5, 95])
            grid = [float(p05)] if abs(p95 - p05) < 1e-12 else np.linspace(float(p05), float(p95), 8).tolist()
            variantes = []
            for v in grid:
                X_mod = bg.copy()
                X_mod[:, pos] = (float(v) - pre.center_[col]) / pre.scale_[col]
                variantes.append(X_mod)
            proms = _pred_promedio_lote(pre, eng, model, np.vstack(variantes), len(grid), n_bg, task)
            efectos[col] = [{"valor": _num(v), **prom} for v, prom in zip(grid, proms)]

        return {"n_base": int(len(bg)), "columnas": efectos}
    except Exception:
        return None


def construir_ficha(
    bundle: dm.DataBundle,
    model: Any,
    *,
    engine: Any = None,
    nombre: str | None = None,
    con_metricas: bool = True,
) -> dict[str, Any]:
    """Ficha del modelo entrenado sobre ``bundle``. Evalúa Test una vez para reportar el error."""
    pre = bundle.preprocessor
    tabular = isinstance(pre, dm.TabularPreprocessor)
    eng = _motor(engine)
    metricas_test = error_tipico = None
    if con_metricas and len(bundle.y_test):
        res = metrics.evaluate_test(eng, model, bundle)
        metricas_test, error_tipico = _metricas(res, bundle.task)
    descartadas = dict(pre.dropped_cols_) if tabular else {}
    descartadas.pop(bundle.target, None)
    resumen_train = _resumen_train_tabular(pre, bundle.X_train, bundle.y_train) if tabular else None
    efecto_modelo = _efecto_modelo_tabular(pre, bundle.X_train, model, eng, bundle.task) if tabular else None
    ficha = {
        "version": FICHA_VERSION,
        "creado": datetime.now().isoformat(timespec="seconds"),
        "nombre": nombre or bundle.report.get("dataset") or bundle.target or "modelo",
        "tipo": bundle.kind,
        "tarea": bundle.task,
        "objetivo": bundle.target,
        "clases": list(bundle.class_names) if bundle.class_names else None,
        "entradas": entradas_tabulares(pre, bundle.X_train) if tabular else [],
        "imagen": None if tabular else {
            "tamano": pre.image_size, "modo": pre.mode, "canales": 1 if pre.mode == "L" else 3,
        },
        "descartadas": descartadas,
        "metricas_test": metricas_test,
        "error_tipico": error_tipico,
        "entrenamiento": {"filas_train": int(pre.fitted_rows_), "particiones": bundle.split.sizes()},
        "resumen_train": resumen_train,
        "efecto_modelo": efecto_modelo,
    }
    return _limpiar(ficha)


def reemplazar_ficha(path: str | Path, ficha: dict[str, Any]) -> None:
    """Reescribe la ficha de un ``.zip`` ya exportado sin tocar los pesos."""
    path = Path(path)
    nuevo = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(path) as origen, zipfile.ZipFile(nuevo, "w", zipfile.ZIP_DEFLATED) as destino:
        for nombre in origen.namelist():
            if nombre != NOMBRE_FICHA:
                destino.writestr(nombre, origen.read(nombre))
        destino.writestr(NOMBRE_FICHA, json.dumps(_limpiar(ficha), ensure_ascii=False, indent=2))
    nuevo.replace(path)


def ficha_desde_checkpoint(blob: dict[str, Any]) -> dict[str, Any]:
    """Ficha reducida para un ``.pt`` suelto: sin objetivo, sin rangos de Train y sin métricas."""
    pre = dm.preprocessor_from_state_dict(blob["preprocessor"])
    tabular = isinstance(pre, dm.TabularPreprocessor)
    config = blob.get("model_config") or {}
    ficha = {
        "version": FICHA_VERSION,
        "creado": None,
        "nombre": "modelo sin ficha",
        "tipo": config.get("kind", "tabular" if tabular else "image"),
        "tarea": pre.task if tabular else "classification",
        "objetivo": None,
        "clases": list(pre.classes_) if pre.classes_ else None,
        "entradas": entradas_tabulares(pre) if tabular else [],
        "imagen": None if tabular else {
            "tamano": pre.image_size, "modo": pre.mode, "canales": 1 if pre.mode == "L" else 3,
        },
        "descartadas": dict(pre.dropped_cols_) if tabular else {},
        "metricas_test": None,
        "error_tipico": None,
        "entrenamiento": {"filas_train": int(pre.fitted_rows_), **_datos_entrenamiento(blob)},
        "resumen_train": None,
        "efecto_modelo": None,
    }
    return _limpiar(ficha)


def _datos_entrenamiento(blob: dict[str, Any]) -> dict[str, Any]:
    config = {k: v for k, v in (blob.get("train_config") or {}).items() if k not in ("checkpoint_path", "device")}
    return {
        "mejor_epoca": blob.get("best_epoch"),
        "mejor_val_loss": blob.get("best_val_loss"),
        "hiperparametros": config,
    }


# ---------------------------------------------------------------------------
# Checkpoint: carga segura
# ---------------------------------------------------------------------------


def _tipos_numpy_seguros() -> list[Any]:
    """Escalares de numpy que el preprocesador deja en el checkpoint (p. ej. ``numpy.str_`` en las
    clases de imágenes). Reconstruirlos solo lee bytes: no ejecuta código."""
    core = getattr(np, "_core", None) or np.core
    dtypes = (np.float32, np.float64, np.int32, np.int64, np.bool_, np.str_)
    return [core.multiarray.scalar, np.dtype, *{type(np.dtype(t)) for t in dtypes}]


def leer_checkpoint(path: str | Path, device: str | None = None) -> dict[str, Any]:
    """Lee el ``.pt`` con ``weights_only=True`` y comprueba que traiga pesos y preprocesador.

    Un ``.pt`` subido por alguien más puede ejecutar código al abrirlo con pickle completo (como
    hace ``trainer_engine.load_checkpoint``). El checkpoint del motor solo trae tensores, números,
    textos, listas y diccionarios, así que el modo seguro de PyTorch lo lee igual.
    """
    import pickle

    import torch

    try:
        with torch.serialization.safe_globals(_tipos_numpy_seguros()):
            blob = torch.load(path, map_location=device or "cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError("El archivo trae objetos que no son pesos de la red; por seguridad no se abre.") from exc
    except (RuntimeError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"No es un checkpoint de PyTorch válido ({exc})") from exc
    if not isinstance(blob, dict) or "model_state" not in blob or "preprocessor" not in blob:
        raise ValueError("El archivo no es un checkpoint del AutoML Harness (faltan pesos o preprocesador).")
    return blob


def cargar_checkpoint(path: str | Path, device: str | None = None, engine: Any = None) -> tuple[Any, dict]:
    """Como ``trainer_engine.load_checkpoint`` pero con la lectura segura de :func:`leer_checkpoint`."""
    blob = leer_checkpoint(path, device)
    config = blob.get("model_config") or {}
    required = ("kind", "input_shape", "n_outputs", "hidden_layers", "dropout")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"el checkpoint no trae model_config ({', '.join(missing)})")
    model = _motor(engine).build_model(
        config["kind"],
        tuple(config["input_shape"]),
        int(config["n_outputs"]),
        tuple(config["hidden_layers"]),
        float(config["dropout"]),
        bool(config.get("batch_norm", False)),
    )
    model.load_state_dict(blob["model_state"])
    model.to(device or "cpu")
    model.eval()
    return model, blob


# ---------------------------------------------------------------------------
# Exportar y abrir
# ---------------------------------------------------------------------------


def _nombre_archivo(nombre: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", nombre).strip("_").lower() or "modelo"
    return f"modelo_{slug[:40]}_{datetime.now():%Y%m%d_%H%M%S}.zip"


def _mismo_preprocesador(a: dict[str, Any], b: dict[str, Any]) -> bool:
    dump = lambda d: json.dumps(_limpiar(d), sort_keys=True, default=str)  # noqa: E731
    return dump(a) == dump(b)


def exportar(
    bundle: dm.DataBundle,
    checkpoint_path: str | Path,
    destino: str | Path,
    *,
    model: Any = None,
    engine: Any = None,
    nombre: str | None = None,
    ficha: dict[str, Any] | None = None,
) -> Path:
    """Escribe el ``.zip`` del modelo y devuelve su ruta.

    ``destino`` puede ser un ``.zip`` o una carpeta (el nombre se genera). Si ``model`` es
    ``None`` se carga del checkpoint. Falla si el checkpoint se entrenó con otros datos.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint {checkpoint_path}")
    blob = leer_checkpoint(checkpoint_path)
    if not _mismo_preprocesador(blob["preprocessor"], bundle.preprocessor.state_dict()):
        raise ValueError("El checkpoint no corresponde a estos datos: su preprocesador es distinto.")
    if ficha is not None:
        ficha_out = _limpiar(dict(ficha))
        if nombre:
            ficha_out["nombre"] = nombre
        ficha_out["entrenamiento"] = dict(ficha_out.get("entrenamiento") or {})
    else:
        if model is None:
            model, _ = cargar_checkpoint(checkpoint_path, engine=engine)
        ficha_out = construir_ficha(bundle, model, engine=engine, nombre=nombre)
    ficha_out["entrenamiento"].update(_limpiar(_datos_entrenamiento(blob)))

    destino = Path(destino)
    if destino.suffix.lower() != ".zip":
        destino = destino / _nombre_archivo(ficha_out["nombre"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporal, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(checkpoint_path, NOMBRE_MODELO)
        zf.writestr(NOMBRE_FICHA, json.dumps(ficha_out, ensure_ascii=False, indent=2))
    temporal.replace(destino)
    return destino


def abrir(ruta: str | Path, device: str | None = None, engine: Any = None) -> tuple[dict[str, Any], Any, dict]:
    """Devuelve ``(ficha, modelo, checkpoint)`` de un ``.zip`` exportado o de un ``.pt`` suelto."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}")
    if not zipfile.is_zipfile(ruta) or _es_checkpoint_torch(ruta):
        model, blob = cargar_checkpoint(ruta, device=device, engine=engine)
        return ficha_desde_checkpoint(blob), model, blob
    with zipfile.ZipFile(ruta) as zf:
        nombres = set(zf.namelist())
        if NOMBRE_MODELO not in nombres or NOMBRE_FICHA not in nombres:
            raise ValueError(f"El .zip no es un paquete de modelo: debe traer {NOMBRE_MODELO} y {NOMBRE_FICHA}.")
        ficha = json.loads(zf.read(NOMBRE_FICHA).decode("utf-8"))
        if int(ficha.get("version", 0)) > FICHA_VERSION:
            raise ValueError(f"La ficha es de una versión más nueva ({ficha['version']}); actualiza el proyecto.")
        carpeta = Path(tempfile.mkdtemp(prefix="uso_red_"))
        try:
            with zf.open(NOMBRE_MODELO) as src, (carpeta / NOMBRE_MODELO).open("wb") as dst:
                shutil.copyfileobj(src, dst)
            model, blob = cargar_checkpoint(carpeta / NOMBRE_MODELO, device=device, engine=engine)
        finally:
            shutil.rmtree(carpeta, ignore_errors=True)
    return ficha, model, blob


def _es_checkpoint_torch(ruta: Path) -> bool:
    """``torch.save`` también escribe un ZIP; se reconoce porque trae ``data.pkl`` dentro."""
    with zipfile.ZipFile(ruta) as zf:
        return any(n.endswith("/data.pkl") or n == "data.pkl" for n in zf.namelist())
