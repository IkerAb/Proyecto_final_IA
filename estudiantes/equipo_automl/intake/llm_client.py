"""Cliente LLM local (Ollama + Qwen) y mock sin red."""

from __future__ import annotations

import json
import os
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


def resolve_provider() -> str:
    ctx = get_context()
    llm = ctx.get("llm") or {}
    env_name = str(llm.get("provider_env") or "INTAKE_LLM_PROVIDER")
    default = str(llm.get("default_provider") or "ollama")
    # Tests / Docker build force mock unless explicitly ollama.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.environ.get(env_name, "mock")
    return os.environ.get(env_name, default).strip().lower() or default


def ollama_healthy(host: str | None = None, timeout: float = 1.5) -> bool:
    base = (host or (get_context().get("llm") or {}).get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            return int(resp.status) == 200
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def propose_decision(summary: dict[str, Any], heuristic: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Devuelve (decision_dict, llm_meta). Si Ollama falla o provider=mock, usa heurística."""
    provider = resolve_provider()
    if provider == "mock" or (provider == "ollama" and not ollama_healthy()):
        decision = dict(heuristic)
        meta = {
            "used": provider == "mock" or True,
            "provider": "mock",
            "calls": 0 if provider == "mock" else 0,
            "fallback": provider == "ollama",
        }
        # Mark used when we intentionally use mock
        meta["used"] = False if provider == "ollama" and meta["fallback"] else (provider == "mock")
        meta["provider"] = "mock"
        meta["calls"] = 0
        return _sanitize_decision(decision, summary), meta

    if provider != "ollama":
        raise ValueError(f"provider desconocido: {provider} (usa ollama|mock)")

    llm = get_context().get("llm") or {}
    host = str(llm.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
    model = str(llm.get("model") or "qwen2.5:1.5b")
    temperature = float(llm.get("temperature") or 0)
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
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": DECISION_SCHEMA,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload.get("message", {}).get("content") or "{}"
        decision = json.loads(text)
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


def _sanitize_decision(decision: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    columns = set(summary.get("columns") or [])
    sheets = set(summary.get("sheets") or [])
    questions: list[dict[str, Any]] = []
    for raw in decision.get("questions") or []:
        try:
            q = Question.from_dict(raw)
        except (KeyError, TypeError, ValueError):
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
        if edit.op == "select_sheet":
            sheet = str(edit.args.get("sheet") or "")
            if sheets and sheet not in sheets:
                continue
        if "columns" in edit.args:
            cols = edit.args.get("columns")
            if isinstance(cols, str):
                cols = [cols]
            edit.args["columns"] = [c for c in (cols or []) if c in columns]
            if edit.op in {"replace_decimal_comma", "strip_unit_suffix", "drop_columns"} and not edit.args["columns"]:
                continue
        if "mapping" in edit.args and isinstance(edit.args["mapping"], dict):
            edit.args["mapping"] = {k: v for k, v in edit.args["mapping"].items() if k in columns}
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
