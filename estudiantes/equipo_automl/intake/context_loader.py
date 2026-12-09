"""Carga y valida intake/context.json (keys desconocidas → error)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CONTEXT_PATH = Path(__file__).resolve().parent / "context.json"

_ALLOWED_TOP = frozenset(
    {
        "version",
        "locale",
        "accepted_native",
        "accepted_native_note",
        "translators",
        "limits",
        "llm",
        "ask_only",
        "never_ask",
        "edit_catalog",
        "warnings",
        "columns",
        "images",
        "hard_rules",
        "handoff",
    }
)


def load_context(path: Path | None = None) -> dict[str, Any]:
    """Carga y valida el archivo ``context.json`` con parámetros y reglas de intake."""
    target = Path(path) if path else CONTEXT_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("context.json debe ser un objeto")
    unknown = set(raw) - _ALLOWED_TOP
    if unknown:
        raise ValueError(f"context.json tiene claves desconocidas: {sorted(unknown)}")
    return raw


@lru_cache(maxsize=1)
def get_context() -> dict[str, Any]:
    """Devuelve la configuración cacheada de ``intake/context.json``."""
    return load_context()
