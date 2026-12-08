"""El LLM decide qué hacer con cada hallazgo; el código valida y, si hace falta, lo sustituye.

Flujo de ``revisar``:

1. ``perfil_dataset`` y ``detectar_hallazgos`` (código) describen el archivo.
2. El LLM (Qwen local vía Ollama) recibe perfil + hallazgos y, para cada uno, elige una opción
   **de las permitidas** y escribe una explicación corta en lenguaje llano.
3. El código descarta lo inválido: opciones fuera de la lista, hallazgos inventados y
   explicaciones con números que no salen del perfil. Lo que falte se completa con la decisión
   por defecto (reglas), así la app funciona igual sin Ollama.
4. Las decisiones técnicas se convierten en propuestas (el usuario las ve y confirma) y las de
   negocio en preguntas para el usuario.

Usa la misma configuración que ``intake/`` (``intake/context.json`` e ``INTAKE_LLM_PROVIDER``).
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

import pandas as pd

from asistente.acciones import accion_para, consecuencia, pregunta_negocio, validar
from asistente.perfil import Hallazgo, detectar_hallazgos, perfil_dataset
from intake.context_loader import get_context
from intake.llm_client import ollama_estado, ollama_healthy, ollama_host, ollama_model, opciones_contexto, resolve_provider

__all__ = ["ollama_estado", "ollama_healthy", "revisar"]

MAX_HALLAZGOS_LLM = 15
MAX_EXPLICACION = 320
MAX_RESUMEN = 700
MAX_TOKENS_RESPUESTA = 900

SISTEMA = (
    "Eres un científico de datos experto. Asesoras a una persona que conoce muy bien su negocio pero "
    "no sabe de machine learning. Recibes el perfil de su archivo y una lista de hallazgos. "
    "Para CADA hallazgo elige UNA de sus 'opciones' permitidas:\n"
    "- Hallazgos 'tecnico': decides tú (por ejemplo imputar/excluir, recortar/mantener).\n"
    "- Hallazgos 'negocio': solo el usuario conoce la respuesta. Elige 'preguntar' salvo que sea "
    "evidente que no cambia nada; ante la duda, pregunta.\n"
    "Escribe en español sencillo, sin jerga (nada de 'imputación', 'leakage', 'outliers'). "
    "Cada explicación: UNA frase que diga por qué, sin repetir la evidencia. No inventes números: usa solo los que "
    "aparecen en los datos. El 'resumen' (2 o 3 frases) cuenta qué viste en el archivo. "
    "Devuelve SOLO JSON válido según el esquema."
)

ESQUEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resumen": {"type": "string"},
        "decisiones": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "hallazgo": {"type": "string"},
                    "opcion": {"type": "string", "enum": ["imputar", "excluir", "recortar", "mantener", "preguntar", "ignorar"]},
                    "explicacion": {"type": "string"},
                },
                "required": ["hallazgo", "opcion", "explicacion"],
            },
        },
    },
    "required": ["resumen", "decisiones"],
}

_EXPLICACION_REGLAS = {
    ("nulos_medios", "imputar"): "Conviene conservarla: los vacíos se rellenan con el valor típico y la columna sigue aportando.",
    ("nulos_medios", "excluir"): "Tiene demasiados vacíos para fiarse de ella.",
    ("atipicos", "recortar"): "Limitar los extremos evita que unos pocos casos raros dominen el aprendizaje.",
    ("atipicos", "mantener"): "Los valores extremos parecen parte normal de los datos.",
    ("fuga", "preguntar"): "Si ese dato solo existe después del resultado, el modelo parecería perfecto pero fallaría en la práctica.",
    ("centinela", "preguntar"): "Si ese valor significa 'no se registró', tratarlo como un número real confundiría al modelo.",
    ("orden", "preguntar"): "Si los valores tienen un orden, usarlo ayuda al modelo con pocos datos.",
}

_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


# ---------------------------------------------------------------------------
# Verificación de números
# ---------------------------------------------------------------------------


def numeros_permitidos(*fuentes: Any) -> set[float]:
    """Todos los números que aparecen en los datos que vio el LLM (y sus formas en %)."""
    texto = " ".join(json.dumps(f, ensure_ascii=False, default=str) for f in fuentes)
    permitidos = {float(i) for i in range(11)}  # "dos columnas", "tres preguntas"…
    for m in _NUM.findall(texto):
        v = float(m.replace(",", "."))
        permitidos.update({v, round(v), round(v, 1)})
        if 0 < abs(v) <= 1:
            permitidos.update({round(100 * v), round(100 * v, 1)})
    return permitidos


def numeros_verificados(texto: str, permitidos: set[float]) -> bool:
    """``True`` si cada número del texto aparece (redondeado) en los datos."""
    for m in _NUM.findall(texto or ""):
        v = float(m.replace(",", "."))
        if not any(abs(v - p) <= 0.051 for p in permitidos):
            return False
    return True


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------


def _llamar_ollama(system: str, user: str, schema: dict[str, Any], max_tokens: int = 0) -> tuple[dict[str, Any], str]:
    llm = get_context().get("llm") or {}
    host = ollama_host()
    model = ollama_model()
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        "keep_alive": "30m",
        # Tope de tokens: un modelo pequeño con salida JSON a veces entra en bucle y genera hasta
        # llenar el contexto (minutos). Cortado, el JSON no parsea y se usan las reglas.
        "options": {"temperature": float(llm.get("temperature") or 0), "num_predict": max_tokens or MAX_TOKENS_RESPUESTA,
                    **opciones_contexto(system, user, max_tokens or MAX_TOKENS_RESPUESTA)},
    }
    req = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return json.loads(payload.get("message", {}).get("content") or "{}"), model


def _pedir_decisiones(perfil: dict[str, Any], hallazgos: list[Hallazgo], automatico: list[str]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    provider = resolve_provider()
    if provider != "ollama":
        return None, {"provider": "reglas", "motivo": "modo mock"}
    if not ollama_healthy():
        return None, {"provider": "reglas", "motivo": "Ollama no está disponible"}
    user = json.dumps({
        "perfil": perfil,
        "se_hace_automaticamente": automatico,
        "hallazgos": [
            {"id": h.id, "clase": h.clase, "columna": h.columna, "evidencia": h.evidencia, "opciones": h.opciones}
            for h in hallazgos[:MAX_HALLAZGOS_LLM]
        ],
    }, ensure_ascii=False)
    try:
        respuesta, model = _llamar_ollama(SISTEMA, user, ESQUEMA)
    except Exception as exc:  # red, JSON roto, timeout → reglas
        return None, {"provider": "reglas", "motivo": f"falló la llamada a Ollama ({type(exc).__name__})"}
    return respuesta, {"provider": "ollama", "model": model}


# ---------------------------------------------------------------------------
# Revisión completa
# ---------------------------------------------------------------------------


def revisar(df: pd.DataFrame, target: str | None) -> dict[str, Any]:
    """Revisión del asistente: resumen, propuestas técnicas, preguntas de negocio y qué se hace solo."""
    perfil = perfil_dataset(df, target)
    hallazgos = detectar_hallazgos(df, target)
    decidibles = [h for h in hallazgos if h.opciones]
    automatico = [h.evidencia for h in hallazgos if h.clase == "info"]

    respuesta, meta = _pedir_decisiones(perfil, decidibles, automatico) if decidibles else (None, {"provider": "reglas", "motivo": "nada que decidir"})
    permitidos = numeros_permitidos(perfil, [h.to_dict() for h in hallazgos])
    por_id = {h.id: h for h in decidibles}
    elegidas: dict[str, tuple[str, str, str]] = {}  # id → (opción, explicación, fuente)
    stats = {"decisiones_llm": 0, "rechazadas": 0, "textos_descartados": 0}

    for raw in (respuesta or {}).get("decisiones") or []:
        if not isinstance(raw, dict):
            stats["rechazadas"] += 1
            continue
        h = por_id.get(str(raw.get("hallazgo")))
        opcion = str(raw.get("opcion", ""))
        if h is None or opcion not in h.opciones or h.id in elegidas:
            stats["rechazadas"] += 1
            continue
        texto = str(raw.get("explicacion") or "").strip()
        if not texto or len(texto) > MAX_EXPLICACION or not numeros_verificados(texto, permitidos):
            stats["textos_descartados"] += 1 if texto else 0
            texto = _EXPLICACION_REGLAS.get((h.tipo, opcion), "")
        elegidas[h.id] = (opcion, texto, "llm")
        stats["decisiones_llm"] += 1

    for h in decidibles:
        if h.id not in elegidas:
            elegidas[h.id] = (h.por_defecto or h.opciones[0], _EXPLICACION_REGLAS.get((h.tipo, h.por_defecto or ""), ""), "reglas")

    propuestas, preguntas, opcionales, sin_cambio = [], [], [], []
    for h in decidibles:
        opcion, texto, fuente = elegidas[h.id]
        if h.clase == "negocio":
            item = {"id": h.id, "pregunta": pregunta_negocio(h, target), "evidencia": h.evidencia,
                    "motivo": texto, "fuente": fuente}
            # Lo que el asistente decidió no preguntar se sigue mostrando (como opcional): el
            # usuario puede corregir al asistente, y así se mide qué tan bien decide el modelo.
            (preguntas if opcion == "preguntar" else opcionales).append(item)
            continue
        accion = accion_para(h, opcion)
        if accion is None:  # decisión técnica que no cambia nada (imputar, mantener): se informa
            sin_cambio.append(f"{h.evidencia} Decidí no cambiarlo: {texto}".strip() if texto else h.evidencia)
            continue
        try:
            accion = validar(accion, df, target)
        except ValueError:
            continue
        accion.motivo = texto
        propuestas.append({"id": h.id, "accion": accion.to_dict(), "texto": consecuencia(accion, df),
                           "evidencia": h.evidencia, "motivo": texto, "fuente": fuente})

    resumen = str((respuesta or {}).get("resumen") or "").strip()
    if not resumen or len(resumen) > MAX_RESUMEN or not numeros_verificados(resumen, permitidos):
        if resumen:
            stats["textos_descartados"] += 1
        resumen = _resumen_reglas(perfil, len(propuestas), len(preguntas))
        meta["resumen"] = "reglas"
    else:
        meta["resumen"] = "llm"

    meta.update(stats)
    meta["decisiones_reglas"] = sum(1 for v in elegidas.values() if v[2] == "reglas")
    return {
        "objetivo": target,
        "resumen": resumen,
        "propuestas": propuestas,
        "preguntas": preguntas,
        "preguntas_opcionales": opcionales,
        "automatico": automatico + sin_cambio,
        "hallazgos": [h.to_dict() for h in hallazgos],
        "decisiones": {k: {"opcion": v[0], "explicacion": v[1], "fuente": v[2]} for k, v in elegidas.items()},
        "llm": meta,
    }


def _resumen_reglas(perfil: dict[str, Any], n_prop: int, n_preg: int) -> str:
    partes = [f"Revisé {perfil['filas']} filas y {perfil['columnas']} columnas."]
    if n_prop or n_preg:
        partes.append(f"Tengo {n_prop} ajuste(s) técnico(s) para que confirmes y {n_preg} pregunta(s) que solo tú puedes responder.")
    else:
        partes.append("No encontré nada que requiera tu decisión.")
    return " ".join(partes)
