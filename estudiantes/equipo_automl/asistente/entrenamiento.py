"""Asesor de configuración de entrenamiento (fase 3): propone una ``TrainConfig`` en lenguaje llano.

Flujo:

1. ``resumen_entrenamiento`` (código puro, sin LLM) lee lo que ya calculó ``data_manager`` en el
   ``DataBundle``: tarea, filas por partición, número de características, desbalance, pesos de
   clase, avisos del reporte y tipo de dato (tabular o imágenes). Nunca toca filas crudas ni Test.
2. El LLM (Qwen local vía Ollama) elige cada hiperparámetro entre **opciones cerradas** y escribe
   una explicación breve en español llano.
3. El código valida cada elección: rechaza valores fuera de rango, inventados o incompatibles con
   el dataset (por ejemplo ``augment=True`` en tabla o ``class_weights=True`` sin desbalance o en
   regresión) y descarta explicaciones con números inventados. Lo que falte o se rechace —y todo el
   flujo si Ollama no está— lo resuelven reglas deterministas.
4. La UI muestra una tarjeta **Aplicar / Descartar** en «2 · Entrenamiento» que llena los controles
   solo cuando el usuario confirma.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any

import numpy as np

import data_manager as dm
from asistente import decision
from asistente.decision import numeros_permitidos, numeros_verificados
from trainer_engine import TrainConfig

MAX_EXPLICACION = 320
MAX_RESUMEN = 700
MAX_TOKENS_RESPUESTA = 950

# Opciones cerradas que el LLM puede elegir (alineadas con presets.py, busqueda.py y los controles de app.py).
OPCIONES_CAPAS: dict[str, tuple[int, ...]] = {
    "16": (16,),
    "32": (32,),
    "64": (64,),
    "128": (128,),
    "64, 32": (64, 32),
    "128, 64": (128, 64),
    "256, 128": (256, 128),
}
OPCIONES_LR: tuple[float, ...] = (0.0001, 0.0003, 0.001, 0.003, 0.01)
OPCIONES_DROPOUT: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)
OPCIONES_WEIGHT_DECAY: tuple[float, ...] = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
OPCIONES_PACIENCIA: tuple[int, ...] = (5, 8, 10, 15, 20)

CAMPOS_DECISION: tuple[str, ...] = (
    "hidden_layers",
    "learning_rate",
    "dropout",
    "weight_decay",
    "class_weights",
    "augment",
    "batch_norm",
    "patience",
)

ETIQUETAS_CAMPOS: dict[str, str] = {
    "hidden_layers": "Capas ocultas",
    "learning_rate": "Learning rate",
    "dropout": "Dropout",
    "weight_decay": "Weight decay (L2)",
    "class_weights": "Pesos por clase",
    "augment": "Data augmentation",
    "batch_norm": "BatchNorm",
    "patience": "Paciencia de Early Stopping",
}

SISTEMA = (
    "Eres un científico de datos experto que ayuda a una persona sin formación técnica a configurar "
    "el entrenamiento de su red neuronal. Recibes el resumen calculado de sus datos preparados (tipo "
    "de dato, tarea, filas, características, desbalance, pesos de clase y avisos del reporte).\n"
    "Elige CADA parámetro exactamente dentro de las opciones cerradas del esquema:\n"
    "- hidden_layers: pocas neuronas/capas (ej. '16' o '32') si hay pocas filas para evitar sobreajuste; "
    "más capacidad ('64, 32', '128, 64', '256, 128') si hay más filas y variables; '64' o '128' en imágenes.\n"
    "- learning_rate: velocidad de aprendizaje (0.01 en tablas muy chicas; 0.001 como base estable).\n"
    "- dropout: 0.1–0.3 para evitar memorizar; más alto si hay riesgo de sobreajuste.\n"
    "- weight_decay: penalización L2 (0.0001 por defecto; 0.001 si hay muchas variables y pocas filas).\n"
    "- class_weights: true SOLO si la tarea es 'classification' Y hay desbalance de clases; false en otro caso.\n"
    "- augment: true SOLO si tipo_dato es 'image'; false si es 'tabular'.\n"
    "- batch_norm: true en imágenes o redes profundas con bastantes datos; false en tablas pequeñas.\n"
    "- patience: más paciencia (15) si hay pocas filas porque la validación oscila; 8 o 10 si hay más filas.\n"
    "Escribe el 'resumen' (2 o 3 frases) y cada 'explicacion' (1 frase corta) en español sencillo, sin jerga "
    "y usando SOLO números que aparezcan en los datos o en el valor elegido. Devuelve SOLO JSON válido."
)

ESQUEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resumen": {"type": "string"},
        "hidden_layers": {
            "type": "object",
            "properties": {
                "valor": {"type": "string", "enum": list(OPCIONES_CAPAS)},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "learning_rate": {
            "type": "object",
            "properties": {
                "valor": {"type": "number", "enum": list(OPCIONES_LR)},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "dropout": {
            "type": "object",
            "properties": {
                "valor": {"type": "number", "enum": list(OPCIONES_DROPOUT)},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "weight_decay": {
            "type": "object",
            "properties": {
                "valor": {"type": "number", "enum": list(OPCIONES_WEIGHT_DECAY)},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "class_weights": {
            "type": "object",
            "properties": {
                "valor": {"type": "boolean"},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "augment": {
            "type": "object",
            "properties": {
                "valor": {"type": "boolean"},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "batch_norm": {
            "type": "object",
            "properties": {
                "valor": {"type": "boolean"},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
        "patience": {
            "type": "object",
            "properties": {
                "valor": {"type": "integer", "enum": list(OPCIONES_PACIENCIA)},
                "explicacion": {"type": "string"},
            },
            "required": ["valor", "explicacion"],
        },
    },
    "required": ["resumen", *CAMPOS_DECISION],
}


# ---------------------------------------------------------------------------
# Entrada calculada con código (sin LLM)
# ---------------------------------------------------------------------------


def resumen_entrenamiento(bundle: dm.DataBundle, prioridad: dict[str, Any] | None = None) -> dict[str, Any]:
    """Calcula con código todo lo que necesita el asesor a partir de ``DataBundle`` (sin leakage)."""
    if bundle is None:
        raise ValueError("Se necesita un DataBundle preparado")
    sizes = bundle.split.sizes()
    shape = tuple(int(s) for s in bundle.input_shape)
    n_features = int(shape[0]) if bundle.kind == "tabular" else int(np.prod(shape))

    desbalance: dict[str, Any] | None = None
    pesos_de_clase: dict[str, float] | None = None
    if bundle.task == "classification":
        dist = bundle.class_distribution() or {}
        train_dist = dist.get("train") or {}
        counts = [int(n) for n in train_dist.values() if n > 0]
        if train_dist and counts:
            min_count = min(counts)
            max_count = max(counts)
            ratio = round(max_count / min_count, 2) if min_count else 1.0
            mayor = max(train_dist.items(), key=lambda kv: kv[1])
            menor = min(train_dist.items(), key=lambda kv: kv[1])
            desbalance = {
                "hay_desbalance": bool(max_count / min_count >= dm.IMBALANCE_WARN_RATIO),
                "ratio": ratio,
                "clase_mayoritaria": str(mayor[0]),
                "conteo_mayoritaria": int(mayor[1]),
                "clase_minoritaria": str(menor[0]),
                "conteo_minoritaria": int(menor[1]),
                "distribucion_train": {str(k): int(v) for k, v in train_dist.items()},
            }
        else:
            desbalance = {"hay_desbalance": False, "ratio": 1.0, "distribucion_train": {}}

        if bundle.class_weights is not None:
            names = bundle.class_names or [str(i) for i in range(len(bundle.class_weights))]
            pesos_de_clase = {str(c): round(float(w), 4) for c, w in zip(names, bundle.class_weights)}

    entrada: dict[str, Any] = {
        "dataset": bundle.report.get("dataset"),
        "tipo_dato": bundle.kind,
        "tarea": bundle.task,
        "filas_train": int(sizes["train"]),
        "filas_val": int(sizes["val"]),
        "filas_test": int(sizes["test"]),
        "filas_totales": int(sum(sizes.values())),
        "forma_entrada": list(shape),
        "num_caracteristicas": n_features,
        "num_salidas": int(bundle.n_outputs),
        "desbalance": desbalance,
        "pesos_de_clase": pesos_de_clase,
        "avisos": list(bundle.report.get("avisos") or []),
    }
    if prioridad:
        entrada["prioridad_negocio"] = prioridad
    return entrada


# ---------------------------------------------------------------------------
# Reglas deterministas (respaldo y base cuando Ollama no está)
# ---------------------------------------------------------------------------


def _regla_capas(filas_tr: int, n_feat: int, es_img: bool) -> tuple[str, str]:
    if es_img:
        if filas_tr < 500:
            return "64", f"Con {filas_tr} imágenes de entrenamiento conviene una capa final chica (64) para evitar sobreajuste."
        return "128", "La red convolucional extrae formas y bordes; una capa densa de 128 neuronas basta para clasificarlas."
    if filas_tr < 300:
        return "16", f"Hay pocas filas ({filas_tr} en entrenamiento), conviene una red chica (16) para evitar sobreajuste."
    if filas_tr < 1000:
        if n_feat <= 15:
            return "32", f"Con {filas_tr} filas y {n_feat} características, una capa de 32 neuronas aprende sin memorizar ruido."
        return "64, 32", f"Con {filas_tr} filas y {n_feat} características, dos capas moderadas (64, 32) capturan relaciones entre variables."
    if filas_tr < 5000:
        if n_feat <= 30:
            return "64, 32", f"Para {filas_tr} filas y {n_feat} características, dos capas (64, 32) equilibran capacidad y generalización."
        return "128, 64", f"Con {n_feat} características y {filas_tr} filas, dos capas amplias (128, 64) aprovechan mejor tantas columnas."
    if n_feat <= 64:
        return "128, 64", f"Con bastantes filas ({filas_tr}), dos capas (128, 64) permiten aprender patrones más detallados."
    return "256, 128", f"Dataset grande ({filas_tr} filas y {n_feat} características): conviene una red amplia (256, 128)."


def reglas_entrenamiento(entrada: dict[str, Any]) -> dict[str, Any]:
    """Calcula decisiones y explicaciones con reglas cuando Ollama no está o falla alguna validación."""
    filas_tr = int(entrada["filas_train"])
    n_feat = int(entrada["num_caracteristicas"])
    es_img = entrada["tipo_dato"] == "image"
    es_clf = entrada["tarea"] == "classification"
    desb = entrada.get("desbalance") or {}
    hay_desb = bool(desb.get("hay_desbalance", False))
    prio = (entrada.get("prioridad_negocio") or {}).get("prioridad")

    capas_key, exp_capas = _regla_capas(filas_tr, n_feat, es_img)

    if not es_img and filas_tr < 300 and n_feat <= 20:
        lr, exp_lr = 0.01, "Con pocas filas y pocas características, un learning rate de 0.01 converge rápido."
    else:
        lr, exp_lr = 0.001, "Learning rate estándar (0.001) para avanzar de forma estable sin saltarse el mínimo."

    if es_img:
        dropout, exp_drop = 0.2, "Apagar el 20 % de las neuronas al entrenar evita que la red memorice imágenes concretas."
    elif filas_tr < 300 and n_feat <= 15:
        dropout, exp_drop = 0.1, "En una red chica con pocos datos, un dropout suave (0.1) ayuda a generalizar sin frenar."
    elif filas_tr < 5000:
        dropout, exp_drop = 0.2, "Un dropout de 0.2 evita que las capas memoricen casos particulares de entrenamiento."
    else:
        dropout, exp_drop = 0.1, "Con bastantes filas en entrenamiento, un dropout suave (0.1) basta contra el sobreajuste."

    if not es_img and filas_tr < 500 and n_feat > 20:
        wd = 0.001
        exp_wd = f"Hay pocas filas ({filas_tr}) para {n_feat} características; un weight decay de 0.001 controla pesos grandes."
    else:
        wd = 0.0001
        exp_wd = "Penalización L2 suave (0.0001) para mantener los pesos pequeños y estables."

    if not es_clf:
        cw, exp_cw = False, "En regresión se predice un número y no hay clases, así que no aplican pesos de clase."
    elif not hay_desb:
        cw, exp_cw = False, "Las clases están balanceadas en entrenamiento; no hace falta ajustar sus pesos."
    elif prio == "no_falsas_alarmas":
        cw = False
        exp_cw = "Hay desbalance, pero priorizaste evitar falsas alarmas, así que no se amplifica la clase minoritaria."
    else:
        cw = True
        exp_cw = (
            f"Hay desbalance en entrenamiento (ratio {desb.get('ratio')}x, minoritaria «{desb.get('clase_minoritaria')}»); "
            "activar pesos por clase evita que el modelo la ignore."
        )

    if es_img:
        aug, exp_aug = True, "En imágenes, aplicar ligeros giros y desplazamientos al entrenar mejora la generalización."
        bn, exp_bn = True, "BatchNorm estabiliza y acelera el entrenamiento de las capas convolucionales en imágenes."
    else:
        aug, exp_aug = False, "El aumento de datos solo aplica a imágenes, no a datos tabulares."
        bn, exp_bn = False, "En datos tabulares ya escalados, una red simple sin BatchNorm suele funcionar igual o mejor."

    if filas_tr < 300:
        patience, exp_pat = 15, f"Con pocas filas ({filas_tr}), la validación oscila más; 15 épocas de paciencia evitan parar antes de tiempo."
    elif filas_tr < 5000:
        patience, exp_pat = 10, "Esperar 10 épocas sin mejora da margen suficiente para detener el entrenamiento a tiempo."
    else:
        patience, exp_pat = 8, f"Con {filas_tr} filas la validación es más estable; 8 épocas de paciencia bastan."

    decisiones = {
        "hidden_layers": (capas_key, exp_capas),
        "learning_rate": (lr, exp_lr),
        "dropout": (dropout, exp_drop),
        "weight_decay": (wd, exp_wd),
        "class_weights": (cw, exp_cw),
        "augment": (aug, exp_aug),
        "batch_norm": (bn, exp_bn),
        "patience": (patience, exp_pat),
    }

    batch_size = 16 if filas_tr < 300 else (32 if filas_tr < 1000 else 64)
    epochs = 40 if es_img else 100
    extras = {
        "batch_size": batch_size,
        "epochs": epochs,
        "optimizer": "adam",
        "lr_scheduler": "plateau" if es_img else "none",
        "grad_clip": 0.0,
    }
    resumen = _resumen_reglas(entrada, decisiones)
    return {"decisiones": decisiones, "extras": extras, "resumen": resumen}


def _resumen_reglas(entrada: dict[str, Any], decisiones: dict[str, tuple[Any, str]]) -> str:
    tipo = "imágenes" if entrada["tipo_dato"] == "image" else "datos tabulares"
    tarea = "clasificación" if entrada["tarea"] == "classification" else "regresión"
    partes = [
        (
            f"Propongo entrenar una red para {tarea} con {tipo} ({entrada['filas_train']} ejemplos de entrenamiento y "
            f"{entrada['num_caracteristicas']} características)."
        )
    ]
    if decisiones["class_weights"][0]:
        partes.append("Activo pesos por clase por el desbalance detectado.")
    if decisiones["augment"][0]:
        partes.append("Incluyo aumento de datos y BatchNorm por tratarse de imágenes.")
    if entrada["filas_train"] < 300:
        partes.append("Uso una arquitectura chica para evitar sobreajuste.")
    return " ".join(partes)


# ---------------------------------------------------------------------------
# Validación estricta de opciones cerradas
# ---------------------------------------------------------------------------


def _match_float(val: Any, opciones: tuple[float, ...]) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    for opt in opciones:
        if math.isclose(f, opt, rel_tol=1e-6, abs_tol=1e-9):
            return opt
    return None


def _normalizar_capas(val: Any) -> str | None:
    if isinstance(val, (list, tuple)):
        try:
            key = ", ".join(str(int(x)) for x in val)
        except (TypeError, ValueError):
            return None
        return key if key in OPCIONES_CAPAS else None
    if isinstance(val, str):
        parts = [p.strip() for p in val.replace(";", ",").split(",") if p.strip()]
        key = ", ".join(parts)
        return key if key in OPCIONES_CAPAS else None
    return None


def validar_opcion(campo: str, raw_val: Any, entrada: dict[str, Any]) -> tuple[bool, Any, str | None]:
    """Valida que el valor esté en las opciones cerradas y sea compatible con el dataset."""
    if campo == "hidden_layers":
        key = _normalizar_capas(raw_val)
        if key is None:
            return False, None, f"capas ocultas fuera de catálogo: {raw_val!r}"
        return True, key, None
    if campo == "learning_rate":
        matched = _match_float(raw_val, OPCIONES_LR)
        return (True, matched, None) if matched is not None else (False, None, f"learning_rate inválido: {raw_val!r}")
    if campo == "dropout":
        matched = _match_float(raw_val, OPCIONES_DROPOUT)
        return (True, matched, None) if matched is not None else (False, None, f"dropout inválido: {raw_val!r}")
    if campo == "weight_decay":
        matched = _match_float(raw_val, OPCIONES_WEIGHT_DECAY)
        return (True, matched, None) if matched is not None else (False, None, f"weight_decay inválido: {raw_val!r}")
    if campo == "patience":
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            return False, None, f"patience inválido: {raw_val!r}"
        f = float(raw_val)
        if not math.isfinite(f) or f != int(f) or int(f) not in OPCIONES_PACIENCIA:
            return False, None, f"patience fuera de opciones: {raw_val!r}"
        return True, int(f), None
    if campo == "class_weights":
        if not isinstance(raw_val, bool):
            return False, None, f"class_weights debe ser booleano: {raw_val!r}"
        if raw_val:
            if entrada["tarea"] != "classification":
                return False, None, "class_weights no aplica en regresión"
            if not (entrada.get("desbalance") or {}).get("hay_desbalance"):
                return False, None, "class_weights solo aplica si hay desbalance"
        return True, raw_val, None
    if campo == "augment":
        if not isinstance(raw_val, bool):
            return False, None, f"augment debe ser booleano: {raw_val!r}"
        if raw_val and entrada["tipo_dato"] != "image":
            return False, None, "augment solo aplica para imágenes"
        return True, raw_val, None
    if campo == "batch_norm":
        if not isinstance(raw_val, bool):
            return False, None, f"batch_norm debe ser booleano: {raw_val!r}"
        return True, raw_val, None
    return False, None, f"campo desconocido: {campo}"


# ---------------------------------------------------------------------------
# Llamada al LLM y consejo completo
# ---------------------------------------------------------------------------


def _pedir_config_llm(entrada: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    provider = decision.resolve_provider()
    if provider != "ollama":
        return None, {"provider": "reglas", "motivo": "modo mock"}
    if not decision.ollama_healthy():
        return None, {"provider": "reglas", "motivo": "Ollama no está disponible"}
    user = json.dumps(
        {
            "datos": entrada,
            "opciones_cerradas": {
                "hidden_layers": list(OPCIONES_CAPAS),
                "learning_rate": list(OPCIONES_LR),
                "dropout": list(OPCIONES_DROPOUT),
                "weight_decay": list(OPCIONES_WEIGHT_DECAY),
                "class_weights": [False, True] if (entrada.get("desbalance") or {}).get("hay_desbalance") else [False],
                "augment": [False, True] if entrada["tipo_dato"] == "image" else [False],
                "batch_norm": [False, True],
                "patience": list(OPCIONES_PACIENCIA),
            },
        },
        ensure_ascii=False,
    )
    try:
        respuesta, model = decision._llamar_ollama(SISTEMA, user, ESQUEMA, max_tokens=MAX_TOKENS_RESPUESTA)
    except Exception as exc:
        return None, {"provider": "reglas", "motivo": f"falló la llamada a Ollama ({type(exc).__name__})"}
    if not isinstance(respuesta, dict):
        return None, {"provider": "reglas", "motivo": "respuesta JSON inválida de Ollama"}
    return respuesta, {"provider": "ollama", "model": model}


def _texto_valor(campo: str, valor: Any) -> str:
    if isinstance(valor, bool):
        return "Sí" if valor else "No"
    if isinstance(valor, tuple):
        return ", ".join(str(x) for x in valor)
    return str(valor)


def aconsejar_entrenamiento(bundle: dm.DataBundle, prioridad: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lee el ``DataBundle``, consulta al LLM (o reglas si falla/no está) y devuelve una propuesta validada."""
    entrada = resumen_entrenamiento(bundle, prioridad=prioridad)
    base = reglas_entrenamiento(entrada)
    reglas_dec = base["decisiones"]
    extras = base["extras"]

    respuesta, meta = _pedir_config_llm(entrada)
    stats = {"decisiones_llm": 0, "rechazadas": 0, "textos_descartados": 0}

    # 1) Validar cada valor elegido contra opciones cerradas y reglas del dominio.
    valores_crudos: dict[str, tuple[Any, str, str]] = {}  # campo -> (valor_canonico, explicacion_raw, fuente)
    for campo in CAMPOS_DECISION:
        regla_val, regla_exp = reglas_dec[campo]
        item = (respuesta or {}).get(campo) if isinstance(respuesta, dict) else None
        if isinstance(item, dict) and "valor" in item:
            ok, norm_val, _err = validar_opcion(campo, item.get("valor"), entrada)
            if ok:
                valores_crudos[campo] = (norm_val, str(item.get("explicacion") or "").strip(), "llm")
                stats["decisiones_llm"] += 1
                continue
            stats["rechazadas"] += 1
        elif respuesta is not None and item is not None:
            stats["rechazadas"] += 1
        valores_crudos[campo] = (regla_val, regla_exp, "reglas")

    # 2) Verificar números en explicaciones y resumen contra la entrada y los valores finalmente elegidos.
    valores_finales = {
        c: (OPCIONES_CAPAS[v[0]] if c == "hidden_layers" else v[0]) for c, v in valores_crudos.items()
    }
    permitidos = numeros_permitidos(entrada, valores_finales)

    decisiones: dict[str, dict[str, Any]] = {}
    for campo in CAMPOS_DECISION:
        canon_val, exp_raw, fuente = valores_crudos[campo]
        regla_val, regla_exp = reglas_dec[campo]
        val_real = OPCIONES_CAPAS[canon_val] if campo == "hidden_layers" else canon_val
        if fuente == "llm":
            exp = exp_raw
            if not exp or len(exp) > MAX_EXPLICACION or not numeros_verificados(exp, permitidos):
                if exp:
                    stats["textos_descartados"] += 1
                exp = regla_exp if canon_val == regla_val else f"Valor recomendado ({_texto_valor(campo, val_real)}) según las características de tus datos."
        else:
            exp = regla_exp
        decisiones[campo] = {
            "valor": val_real,
            "texto_valor": _texto_valor(campo, val_real),
            "explicacion": exp,
            "fuente": fuente,
        }

    resumen = str((respuesta or {}).get("resumen") or "").strip() if isinstance(respuesta, dict) else ""
    if not resumen or len(resumen) > MAX_RESUMEN or not numeros_verificados(resumen, permitidos):
        if resumen:
            stats["textos_descartados"] += 1
        resumen = base["resumen"]
        meta["resumen"] = "reglas"
    else:
        meta["resumen"] = "llm"

    meta.update(stats)
    meta["decisiones_reglas"] = sum(1 for d in decisiones.values() if d["fuente"] == "reglas")

    train_config = TrainConfig(
        learning_rate=float(decisiones["learning_rate"]["valor"]),
        batch_size=int(extras["batch_size"]),
        epochs=int(extras["epochs"]),
        optimizer=str(extras["optimizer"]),
        weight_decay=float(decisiones["weight_decay"]["valor"]),
        hidden_layers=tuple(decisiones["hidden_layers"]["valor"]),
        dropout=float(decisiones["dropout"]["valor"]),
        patience=int(decisiones["patience"]["valor"]),
        class_weights=bool(decisiones["class_weights"]["valor"]),
        augment=bool(decisiones["augment"]["valor"]),
        batch_norm=bool(decisiones["batch_norm"]["valor"]),
        lr_scheduler=str(extras["lr_scheduler"]),
        grad_clip=float(extras["grad_clip"]),
    )
    config_dict = {k: v for k, v in asdict(train_config).items() if k != "checkpoint_path"}

    return {
        "entrada": entrada,
        "train_config": train_config,
        "config_dict": config_dict,
        "decisiones": decisiones,
        "resumen": resumen,
        "llm": meta,
    }


def formatear_consejo(propuesta: dict[str, Any]) -> str:
    """Formatea la tarjeta de propuesta de entrenamiento en Markdown claro para el usuario."""
    meta = propuesta["llm"]
    quien = (
        f"Qwen local (`{meta.get('model')}`)"
        if meta.get("provider") == "ollama"
        else f"reglas automáticas ({meta.get('motivo', 'sin LLM')})"
    )
    lineas = [
        "### 🧠 Asesor de configuración de entrenamiento",
        propuesta["resumen"],
        f"_Propone: {quien}._",
        "",
    ]
    for campo in CAMPOS_DECISION:
        d = propuesta["decisiones"][campo]
        etiqueta = ETIQUETAS_CAMPOS[campo]
        lineas.append(f"- **{etiqueta}:** `{d['texto_valor']}` — {d['explicacion']}")
    cfg = propuesta["config_dict"]
    sched = "ReduceLROnPlateau" if cfg["lr_scheduler"] == "plateau" else "apagado"
    lineas.append(
        f"\n_Además se ajustan batch size `{cfg['batch_size']}`, épocas máximas `{cfg['epochs']}`, "
        f"optimizador `{cfg['optimizer']}` y scheduler `{sched}`._"
    )
    return "\n".join(lineas)
