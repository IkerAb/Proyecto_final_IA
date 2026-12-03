"""Aplicador determinista del catálogo de ediciones (solo tras confirmación del usuario)."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from intake.schema import ProposedEdit

_UNIT = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*[a-zA-Z%°]+\s*$")


def apply_dataframe_edits(
    df: pd.DataFrame,
    edits: list[ProposedEdit],
    *,
    confirmed_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Aplica solo ediciones confirmadas (o todas si ``requires_confirm`` es False).

    Sin confirmación de una edición que muta, esa edición se omite (invariante).
    """
    out = df.copy()
    log: list[dict[str, Any]] = []
    confirmed = confirmed_ids if confirmed_ids is not None else set()

    for edit in edits:
        if edit.requires_confirm and edit.id not in confirmed:
            log.append({"id": edit.id, "op": edit.op, "applied": False, "reason": "sin confirmación"})
            continue
        before_cols = list(out.columns)
        out = _apply_one(out, edit)
        log.append(
            {
                "id": edit.id,
                "op": edit.op,
                "applied": True,
                "args": dict(edit.args),
                "columns_before": before_cols,
                "columns_after": list(out.columns),
            }
        )
    return out, log


def _apply_one(df: pd.DataFrame, edit: ProposedEdit) -> pd.DataFrame:
    op = edit.op
    args = edit.args
    if op == "replace_decimal_comma":
        cols = _columns(df, args.get("columns"))
        out = df.copy()
        for col in cols:
            out[col] = out[col].map(_decimal_comma_cell)
        return out
    if op == "strip_unit_suffix":
        cols = _columns(df, args.get("columns"))
        out = df.copy()
        for col in cols:
            out[col] = out[col].map(_strip_unit_cell)
        return out
    if op == "drop_columns":
        cols = _columns(df, args.get("columns"))
        return df.drop(columns=cols, errors="ignore")
    if op == "rename_columns":
        mapping = {str(k): str(v) for k, v in dict(args.get("mapping") or {}).items() if str(k) in df.columns}
        return df.rename(columns=mapping)
    if op == "drop_preamble_lines":
        # El DataFrame ya está cargado; las líneas de preámbulo se filtran en convert.
        # Aquí se permite dropear filas cuyo primer valor empiece por # o 'sep='.
        mask = ~df.astype(str).iloc[:, 0].str.match(r"^\s*(#|sep=)", na=False)
        return df.loc[mask].reset_index(drop=True)
    if op == "set_header_row":
        # Tras cargar sin header, la fila N pasa a ser nombres.
        row = int(args.get("row", 0))
        if row < 0 or row >= len(df):
            raise ValueError(f"header_row fuera de rango: {row}")
        header = [str(v).strip() for v in df.iloc[row].tolist()]
        body = df.iloc[row + 1 :].copy()
        body.columns = header
        return body.reset_index(drop=True)
    if op in ("select_sheet", "flatten_json_once", "set_image_label_source", "reject_file"):
        # Estas ops se resuelven en convert/gate, no sobre un DataFrame ya materializado.
        return df
    raise ValueError(f"op desconocida: {op}")


def _columns(df: pd.DataFrame, raw: Any) -> list[str]:
    if raw is None:
        return list(df.columns)
    if isinstance(raw, str):
        raw = [raw]
    cols = [str(c) for c in raw]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"columnas inexistentes: {missing}")
    return cols


def _decimal_comma_cell(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+,\d+", text):
        return text.replace(",", ".")
    return value


def _strip_unit_cell(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    text = str(value).strip()
    match = _UNIT.match(text)
    if not match:
        return value
    return match.group(1).replace(",", ".")
