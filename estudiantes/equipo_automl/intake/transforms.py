"""Aplicador determinista del catálogo de ediciones (solo tras confirmación del usuario). Con polars."""

from __future__ import annotations

from typing import Any

import polars as pl

from intake.schema import ProposedEdit

_DECIMAL_COMMA = r"^[+-]?\d+,\d+$"
_UNIT = r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*[a-zA-Z%°]+\s*$"


def apply_dataframe_edits(
    df: pl.DataFrame,
    edits: list[ProposedEdit],
    *,
    confirmed_ids: set[str] | None = None,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Aplica solo ediciones confirmadas (o todas si ``requires_confirm`` es False).

    Sin confirmación de una edición que muta, esa edición se omite (invariante).
    """
    out = df.clone()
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


def _apply_one(df: pl.DataFrame, edit: ProposedEdit) -> pl.DataFrame:
    op = edit.op
    args = edit.args
    if op == "replace_decimal_comma":
        return df.with_columns(_decimal_comma(c) for c in _text_columns(df, args.get("columns")))
    if op == "strip_unit_suffix":
        return df.with_columns(_strip_unit(c) for c in _text_columns(df, args.get("columns")))
    if op == "drop_columns":
        return df.drop(_columns(df, args.get("columns")), strict=False)
    if op == "rename_columns":
        mapping = {str(k): str(v) for k, v in dict(args.get("mapping") or {}).items() if str(k) in df.columns}
        return df.rename(mapping)
    if op == "drop_preamble_lines":
        # Las líneas de preámbulo se filtran al leer; aquí se quitan filas cuyo primer valor
        # empiece por # o 'sep='.
        first = pl.col(df.columns[0]).cast(pl.String)
        return df.filter(~first.str.contains(r"^\s*(#|sep=)").fill_null(False))
    if op == "set_header_row":
        # Tras cargar sin header, la fila N pasa a ser nombres.
        row = int(args.get("row", 0))
        if row < 0 or row >= df.height:
            raise ValueError(f"header_row fuera de rango: {row}")
        header = [str(v).strip() for v in df.row(row)]
        body = df.slice(row + 1).cast(pl.String)
        return body.rename(dict(zip(body.columns, header)))
    if op in ("select_sheet", "flatten_json_once", "set_image_label_source", "reject_file", "read_text_table"):
        # Estas ops se resuelven en convert/gate, no sobre una tabla ya materializada.
        return df
    raise ValueError(f"op desconocida: {op}")


def _columns(df: pl.DataFrame, raw: Any) -> list[str]:
    if raw is None:
        return list(df.columns)
    if isinstance(raw, str):
        raw = [raw]
    cols = [str(c) for c in raw]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"columnas inexistentes: {missing}")
    return cols


def _text_columns(df: pl.DataFrame, raw: Any) -> list[str]:
    """Solo las columnas de texto: una columna ya numérica no tiene comas ni unidades que quitar."""
    return [c for c in _columns(df, raw) if df.schema[c] == pl.String]


def _decimal_comma(col: str) -> pl.Expr:
    value = pl.col(col).str.strip_chars()
    return pl.when(value.str.contains(_DECIMAL_COMMA)).then(value.str.replace(",", ".")).otherwise(pl.col(col)).alias(col)


def _strip_unit(col: str) -> pl.Expr:
    number = pl.col(col).str.extract(_UNIT, 1)
    return pl.when(number.is_not_null()).then(number.str.replace(",", ".")).otherwise(pl.col(col)).alias(col)
