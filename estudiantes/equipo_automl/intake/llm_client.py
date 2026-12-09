"""Cliente LLM local (Ollama + Qwen) y mock sin red."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from intake.context_loader import get_context
from intake.schema import EDIT_CATALOG, ProposedEdit, Question


DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "prompt": {"type": "string"},
                    "choices": {"type": "array", "items": {"type": "string"}},
                    "required": {"type": "boolean"},
                },
                "required": ["id", "prompt"],
            },
        },
        "proposed_edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "op": {"type": "string"},
                    "args": {"type": "object"},
                    "preview": {"type": "string"},
                    "requires_confirm": {"type": "boolean"},
                },
                "required": ["id", "op"],
            },
        },
        "warnings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "column": {"type": "string"},
                    "detail": {"type": "string"},
                },
                "required": ["code", "detail"],
            },
        },
        "suggested_target": {"type": ["string", "null"]},
        "suggested_task": {"type": ["string", "null"]},
        "suggested_exclude": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["questions", "proposed_edits", "warnings"],
}


CONTEXTO_BASE = 4096  # el de Ollama por defecto
CONTEXTOS_GRANDES = (8192, 16384)  # el modelo admite más, pero cada salto pide memoria
CARACTERES_POR_TOKEN = 2.8  # por lo bajo, para JSON en español: mejor sobrar que recortar


def opciones_contexto(system: str, user: str, max_tokens: int) -> dict[str, int]:
    """``num_ctx`` solo cuando el pedido no cabe en el contexto base.

    Ollama recorta sin avisar lo que no cabe, así que un dataset ancho o con documentación larga
    perdería columnas. Los pedidos chicos no lo mandan: cambiarlo hace que Ollama recargue el modelo.
    """
    necesarios = int((len(system) + len(user)) / CARACTERES_POR_TOKEN) + max_tokens + 200
    if necesarios <= CONTEXTO_BASE:
        return {}
    return {"num_ctx": next((n for n in CONTEXTOS_GRANDES if necesarios <= n), CONTEXTOS_GRANDES[-1])}


_ESTADO_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_ESTADO_TTL_S = 10.0


def reset_estado_cache() -> None:
    """Limpia la caché de disponibilidad de Ollama (útil en pruebas)."""
    _ESTADO_CACHE.clear()


def ollama_host() -> str:
    """Host de Ollama: prioriza ``OLLAMA_HOST`` (añadiendo ``http://`` si falta) sobre ``context.json``."""
    raw = (os.environ.get("OLLAMA_HOST") or "").strip()
    if raw:
        if not raw.startswith(("http://", "https://")):
            raw = f"http://{raw}"
        return raw.rstrip("/")
    llm = get_context().get("llm") or {}
    return str(llm.get("ollama_host") or "http://127.0.0.1:11434").strip().rstrip("/")


def ollama_model() -> str:
    """Modelo Ollama activo: prioriza ``INTAKE_LLM_MODEL`` sobre ``context.json`` (por defecto ``qwen2.5:3b``)."""
    env_model = (os.environ.get("INTAKE_LLM_MODEL") or "").strip()
    if env_model:
        return env_model
    llm = get_context().get("llm") or {}
    return str(llm.get("model") or "qwen2.5:3b").strip()


def _modelo_en_tags(modelo: str, tags: list[Any]) -> bool:
    target = (modelo or "").strip().lower()
    if not target:
        return False
    for item in tags or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("model") or "").strip().lower()
        if not name:
            continue
        if name == target or name == f"{target}:latest":
            return True
        if ":" not in target and name.startswith(f"{target}:"):
            return True
    return False


def ollama_estado(timeout: float = 1.5, *, force: bool = False) -> dict[str, Any]:
    """Consulta ``/api/tags`` con caché de 10 s y reporta si el servidor y el modelo están listos."""
    host = ollama_host()
    modelo = ollama_model()
    key = (host, modelo)
    now = time.monotonic()
    if not force:
        cached = _ESTADO_CACHE.get(key)
        if cached and (now - cached[0]) < _ESTADO_TTL_S:
            return dict(cached[1])
    servidor = False
    modelo_listo = False
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) == 200:
                servidor = True
                raw_bytes = resp.read() if hasattr(resp, "read") else b"{}"
                text = raw_bytes.decode("utf-8", errors="ignore") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
                payload = json.loads(text) if text.strip() else {}
                modelo_listo = _modelo_en_tags(modelo, payload.get("models") or [])
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        servidor = False
        modelo_listo = False
    res = {"servidor": servidor, "modelo_listo": modelo_listo, "host": host, "modelo": modelo}
    _ESTADO_CACHE[key] = (now, res)
    return dict(res)


def resolve_provider() -> str:
    """Determina el proveedor LLM activo (``ollama`` o ``mock``) según entorno y contexto."""
    ctx = get_context()
    llm = ctx.get("llm") or {}
    env_name = str(llm.get("provider_env") or "INTAKE_LLM_PROVIDER")
    default = str(llm.get("default_provider") or "ollama")
    # Tests / Docker build force mock unless explicitly ollama.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.environ.get(env_name, "mock")
    return os.environ.get(env_name, default).strip().lower() or default


def ollama_healthy(host: str | None = None, timeout: float = 1.5) -> bool:
    """Comprueba si Ollama responde y tiene listo el modelo configurado."""
    if host is None:
        est = ollama_estado(timeout=timeout)
        return bool(est["servidor"] and est["modelo_listo"])
    base = host.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) == 200
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def propose_decision(summary: dict[str, Any], heuristic: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Devuelve (decision_dict, llm_meta). Si Ollama falla o provider=mock, usa heurística."""
    provider = resolve_provider()
    if provider == "mock":
        meta = {"used": True, "provider": "mock", "calls": 0, "fallback": False}
        return _sanitize_decision(dict(heuristic), summary), meta
    if provider == "ollama" and not ollama_healthy():
        meta = {"used": False, "provider": "mock", "calls": 0, "fallback": True}
        return _sanitize_decision(dict(heuristic), summary), meta

    if provider != "ollama":
        raise ValueError(f"provider desconocido: {provider} (usa ollama|mock)")

    system = (
        "Eres el asistente de intake del AutoML Harness. "
        "Devuelve SOLO JSON válido según el schema. "
        "Solo puedes proponer ops del catálogo. No inventes filas ni clases. "
        "Las ediciones requieren confirmación del usuario."
    )
    user = json.dumps(
        {
            "summary": summary,
            "heuristic_decision": heuristic,
            "edit_catalog": sorted(EDIT_CATALOG),
            "instruction": "Mejora o confirma questions/proposed_edits/warnings; no borres gaps bloqueantes.",
        },
        ensure_ascii=False,
    )
    try:
        decision, model = _chat(system, user, DECISION_SCHEMA, _limite("max_tokens_llm", 800))
        sanitized = _sanitize_decision(decision, summary)
        return sanitized, {"used": True, "provider": "ollama", "calls": 1, "model": model}
    except Exception:
        # Cualquier fallo → heurística (sin APIs de pago).
        return _sanitize_decision(heuristic, summary), {
            "used": False,
            "provider": "mock",
            "calls": 0,
            "fallback": True,
            "error": "ollama_failed",
        }


READING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "formato": {"type": "string", "enum": ["delimitado", "espacios", "ancho_fijo", "markdown"]},
        "separador": {"type": "string", "enum": [",", ";", "tab", "|", "ninguno"]},
        "primera_fila_es_encabezado": {"type": "boolean"},
        "lineas_a_saltar": {"type": "integer", "minimum": 0, "maximum": 30},
        "nombres_columnas": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["formato", "separador", "primera_fila_es_encabezado", "lineas_a_saltar", "nombres_columnas"],
}

READING_SYSTEM = (
    "Eres experto en formatos de archivos de datos. Recibes las primeras líneas de un archivo de texto "
    "(cada una con su número, desde 0) y, si existe, su documentación. Decide CÓMO leerlo como tabla; "
    "no copies ni inventes datos.\n"
    "- formato: 'delimitado' (un carácter separa los campos), 'espacios' (uno o más espacios), "
    "'ancho_fijo' (columnas alineadas por posición) o 'markdown' (filas con |).\n"
    "- separador: solo si es 'delimitado'; si no, 'ninguno'.\n"
    "- lineas_a_saltar: líneas de título, comentarios o vacías ANTES de la tabla (o de su encabezado).\n"
    "- primera_fila_es_encabezado: true si, después de saltar, la primera fila son nombres de columna.\n"
    "- nombres_columnas: solo si NO hay encabezado y la documentación enumera las columnas en orden: "
    "esos nombres, uno por columna. Si no, lista vacía.\n"
    "Devuelve SOLO JSON según el esquema."
)


def propose_reading(
    nombre: str, muestra: str, descripcion: str | None, heuristica: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Qwen elige cómo leer un texto como tabla (opciones cerradas). ``None`` si no hay LLM o falla:
    el gate usa entonces la receta de reglas. Nunca devuelve filas."""
    provider = resolve_provider()
    if provider != "ollama":
        return None, {"used": False, "provider": "mock", "calls": 0}
    if not ollama_healthy():
        return None, {"used": False, "provider": "mock", "calls": 0, "fallback": True}
    user = json.dumps(
        {
            "archivo": nombre,
            "primeras_lineas": muestra,
            "documentacion": (descripcion or "")[:6000] or None,
            "lectura_por_reglas": heuristica,
        },
        ensure_ascii=False,
    )
    try:
        raw, model = _chat(READING_SYSTEM, user, READING_SCHEMA, _limite("max_tokens_lectura", 400))
    except Exception:
        return None, {"used": False, "provider": "mock", "calls": 0, "fallback": True, "error": "ollama_failed"}
    if not isinstance(raw, dict):
        return None, {"used": False, "provider": "ollama", "calls": 1, "model": model, "error": "respuesta_invalida"}
    receta = {
        "formato": raw.get("formato"),
        "separador": raw.get("separador"),
        "encabezado": bool(raw.get("primera_fila_es_encabezado", True)),
        "saltar": raw.get("lineas_a_saltar") or 0,
        "nombres": [] if raw.get("primera_fila_es_encabezado", True) else list(raw.get("nombres_columnas") or []),
        "origen": "qwen",
    }
    return receta, {"used": True, "provider": "ollama", "calls": 1, "model": model}


NAMES_SYSTEM = (
    "Recibes los primeros renglones de una tabla SIN encabezado y la documentación del archivo. "
    "La documentación describe las columnas en orden (en una lista o en una frase). Da exactamente un "
    "nombre corto por columna, en el mismo orden, en minúsculas y con guiones bajos (por ejemplo "
    "'meses_antiguedad'). Usa las palabras de la documentación; no inventes columnas. "
    "Devuelve SOLO JSON según el esquema."
)


def propose_column_names(descripcion: str, filas: list[list[Any]]) -> tuple[list[str], dict[str, Any]]:
    """Nombres para una tabla sin encabezado, sacados de su documentación. ``[]`` si no hay LLM, si
    falla o si no devuelve exactamente un nombre único por columna."""
    n = len(filas[0]) if filas else 0
    if not n or not descripcion or resolve_provider() != "ollama" or not ollama_healthy():
        return [], {"used": False, "calls": 0}
    schema = {
        "type": "object",
        "properties": {"nombres": {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}},
        "required": ["nombres"],
    }
    user = json.dumps({"columnas": n, "primeros_renglones": filas[:5], "documentacion": descripcion[:6000]},
                      ensure_ascii=False, default=str)
    try:
        raw, model = _chat(NAMES_SYSTEM, user, schema, _limite("max_tokens_lectura", 400))
    except Exception:
        return [], {"used": False, "calls": 0, "error": "ollama_failed"}
    nombres = [re.sub(r"\W+", "_", str(x).strip().lower()).strip("_") for x in (raw or {}).get("nombres") or []]
    if len(nombres) != n or len(set(nombres)) != n or not all(nombres):
        return [], {"used": True, "calls": 1, "model": model, "descartados": True}
    return nombres, {"used": True, "calls": 1, "model": model}


def _limite(clave: str, defecto: int) -> int:
    return int((get_context().get("limits") or {}).get(clave) or defecto)


def _chat(system: str, user: str, schema: dict[str, Any], max_tokens: int) -> tuple[Any, str]:
    """Una llamada a Ollama con salida JSON. ``num_predict`` corta la generación: un modelo pequeño
    con salida JSON a veces entra en bucle y genera hasta llenar el contexto (minutos); cortado, el
    JSON no parsea y quien llama usa la heurística."""
    llm = get_context().get("llm") or {}
    host = ollama_host()
    model = ollama_model()
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        "keep_alive": "30m",
        "options": {"temperature": float(llm.get("temperature") or 0), "num_predict": max_tokens,
                    **opciones_contexto(system, user, max_tokens)},
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return json.loads(payload.get("message", {}).get("content") or "{}"), model


# Ops que cambian celdas o columnas: siempre piden confirmación, diga lo que diga el LLM.
_MUTATING_OPS = frozenset(
    {"replace_decimal_comma", "strip_unit_suffix", "drop_columns", "rename_columns", "drop_preamble_lines",
     "set_header_row", "flatten_json_once"}
)
# Ops que solo arma el código (el LLM no puede proponerlas ni cambiarlas).
_CODE_ONLY_OPS = frozenset({"read_text_table"})


_CELL_PATTERNS = {
    "replace_decimal_comma": re.compile(r"^\s*[+-]?\d+,\d+\s*$"),
    "strip_unit_suffix": re.compile(r"^\s*\d+(?:[.,]\d+)?\s*[a-zA-Z%°]+"),
}
_GENERIC_COL = re.compile(r"(col|column)_\d+")


def _sample_matches(summary: dict[str, Any], column: str, op: str) -> bool:
    pattern = _CELL_PATTERNS[op]
    return any(isinstance(row.get(column), str) and pattern.search(row[column])
               for row in summary.get("sample_rows") or [] if isinstance(row, dict))


def _sample_has_preamble(summary: dict[str, Any]) -> bool:
    rows = [r for r in summary.get("sample_rows") or [] if isinstance(r, dict) and r]
    return any(re.match(r"^\s*(#|sep=)", str(next(iter(r.values())))) for r in rows)


def _default_preview(edit: ProposedEdit) -> str:
    cols = ", ".join(f"«{c}»" for c in edit.args.get("columns") or [])
    return {
        "replace_decimal_comma": f"Convertir comas decimales en {cols}",
        "strip_unit_suffix": f"Quitar sufijo de unidad en {cols}",
        "drop_columns": f"Quitar las columnas {cols}",
        "rename_columns": "Renombrar: " + ", ".join(f"«{k}» → «{v}»" for k, v in (edit.args.get("mapping") or {}).items()),
        "set_header_row": f"Usar la fila {edit.args.get('row', 0)} como nombres de columna",
        "drop_preamble_lines": "Quitar filas de comentarios (#, sep=)",
    }.get(edit.op, edit.op)


def _sanitize_decision(decision: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    columns = set(summary.get("columns") or [])
    sheets = set(summary.get("sheets") or [])
    # Solo se pregunta lo que context.json permite: un modelo pequeño inventa preguntas que nadie
    # puede contestar ("¿Qué tipo de animal es este?") y la carga se queda esperando para siempre.
    ask_only = set(get_context().get("ask_only") or [])
    questions: list[dict[str, Any]] = []
    for raw in decision.get("questions") or []:
        try:
            q = Question.from_dict(raw)
        except (KeyError, TypeError, ValueError):
            continue
        if ask_only and q.id not in ask_only:
            continue
        if q.id == "sheet" and q.choices:
            q.choices = [c for c in q.choices if c in sheets] or list(sheets)
        questions.append(q.to_dict())

    edits: list[dict[str, Any]] = []
    for raw in decision.get("proposed_edits") or []:
        try:
            edit = ProposedEdit.from_dict(raw)
        except (KeyError, TypeError, ValueError):
            continue
        if edit.op in _CODE_ONLY_OPS:
            continue
        if edit.op in _MUTATING_OPS:
            edit.requires_confirm = True
        if edit.op == "select_sheet":
            sheet = str(edit.args.get("sheet") or "")
            if sheets and sheet not in sheets:
                continue
        if "columns" in edit.args:
            cols = edit.args.get("columns")
            if isinstance(cols, str):
                cols = [cols]
            edit.args["columns"] = [c for c in (cols or []) if c in columns]
            if edit.op in _CELL_PATTERNS:
                # Solo columnas donde la muestra de verdad tiene comas decimales o unidades.
                edit.args["columns"] = [c for c in edit.args["columns"] if _sample_matches(summary, c, edit.op)]
            if edit.op in {"replace_decimal_comma", "strip_unit_suffix", "drop_columns"} and not edit.args["columns"]:
                continue
        elif edit.op in _CELL_PATTERNS:
            continue  # sin columnas no hay nada que convertir
        if edit.op == "rename_columns":
            mapping = edit.args.get("mapping") if isinstance(edit.args.get("mapping"), dict) else {}
            mapping = {str(k): str(v).strip() for k, v in mapping.items()
                       if k in columns and str(v).strip() and str(v).strip() != k}
            if not mapping:
                continue
            edit.args["mapping"] = mapping
        if edit.op == "set_header_row" and not (columns and all(_GENERIC_COL.fullmatch(c) for c in columns)):
            continue  # la tabla ya tiene encabezado: convertir una fila de datos en nombres la rompe
        if edit.op == "drop_preamble_lines" and not _sample_has_preamble(summary):
            continue
        if not edit.preview:
            edit.preview = _default_preview(edit)
        edits.append(edit.to_dict())

    warnings = []
    for w in decision.get("warnings") or []:
        if not isinstance(w, dict) or "code" not in w or "detail" not in w:
            continue
        col = w.get("column")
        if col is not None and columns and str(col) not in columns:
            continue
        warnings.append({"code": str(w["code"]), "column": col, "detail": str(w["detail"])})

    target = decision.get("suggested_target")
    if target is not None and columns and str(target) not in columns:
        target = None
    exclude = [c for c in (decision.get("suggested_exclude") or []) if not columns or c in columns]
    task = decision.get("suggested_task")
    if task not in (None, "classification", "regression"):
        task = None

    return {
        "questions": questions,
        "proposed_edits": edits,
        "warnings": warnings,
        "suggested_target": target,
        "suggested_task": task,
        "suggested_exclude": exclude,
    }
