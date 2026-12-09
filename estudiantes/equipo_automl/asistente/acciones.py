"""Catálogo de acciones del asistente, su validación y la receta de cambios.

El LLM no escribe código ni toca filas: elige acciones de este catálogo. Aquí se valida cada una
(columna que existe, valores en rango) y se traduce a lo que ya sabe hacer ``data_manager``:

* ``excluir_columnas``   → ``exclude_columns`` de ``prepare_tabular``
* ``orden_categorias``   → ``ordinal_orders``
* ``recortar_atipicos``  → ``clip_outliers`` (percentiles calculados solo con Train)
* ``marcar_como_nulo``   → reemplazo fila a fila antes de partir (no usa estadísticos de otras
  filas, así que no hay leakage); luego ``data_manager`` imputa con la mediana de Train.

La receta es la lista de acciones aceptadas: se guarda en JSON, se puede deshacer y se vuelve a
aplicar sobre el archivo original para reproducir el entrenamiento.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from asistente.perfil import Hallazgo

CATALOGO = frozenset({"excluir_columnas", "orden_categorias", "recortar_atipicos", "marcar_como_nulo"})
PERCENTIL_BAJO = (0.0, 5.0)
PERCENTIL_ALTO = (95.0, 100.0)


@dataclass
class Accion:
    """Operación tabular reversible propuesta por el asistente de datos."""

    op: str
    args: dict[str, Any]
    origen: str  # id del hallazgo que la motivó
    motivo: str = ""  # explicación en lenguaje llano (del LLM si pasó la verificación)

    def to_dict(self) -> dict[str, Any]:
        """Serializa la acción a un diccionario JSON-compatible."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Accion":
        """Reconstruye una instancia de Accion desde un diccionario serializado."""
        return cls(op=str(raw["op"]), args=dict(raw.get("args") or {}), origen=str(raw.get("origen", "")),
                   motivo=str(raw.get("motivo", "")))


@dataclass
class Receta:
    """Conjunto ordenado de acciones de limpieza confirmadas para un dataset."""

    acciones: list[Accion] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa la receta completa a diccionario."""
        return {"acciones": [a.to_dict() for a in self.acciones]}

    def to_json(self) -> str:
        """Devuelve la receta serializada como JSON legible."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Receta":
        """Reconstruye una Receta desde un diccionario opcional."""
        return cls([Accion.from_dict(a) for a in (raw or {}).get("acciones", [])])


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------


def validar(accion: Accion, df: pd.DataFrame, target: str | None) -> Accion:
    """Devuelve la acción normalizada o lanza ``ValueError`` si no es aplicable a este dataset."""
    if accion.op not in CATALOGO:
        raise ValueError(f"acción fuera del catálogo: {accion.op}")
    args = dict(accion.args)
    cols = set(map(str, df.columns))

    if accion.op == "excluir_columnas":
        pedidas = args.get("columnas")
        pedidas = [pedidas] if isinstance(pedidas, str) else list(pedidas or [])
        validas = [str(c) for c in pedidas if str(c) in cols and str(c) != target]
        if not validas:
            raise ValueError("ninguna columna válida para excluir")
        args = {"columnas": validas}
    elif accion.op in {"orden_categorias", "marcar_como_nulo"}:
        col = str(args.get("columna", ""))
        if col not in cols or col == target:
            raise ValueError(f"columna inexistente o es el objetivo: {col!r}")
        if accion.op == "orden_categorias":
            presentes = set(df[col].dropna().astype(str))
            orden = [str(v) for v in args.get("orden") or []]
            if len(orden) < 2 or len(set(orden)) != len(orden) or not presentes <= set(orden):
                raise ValueError(f"el orden de «{col}» no cubre sus valores")
            args = {"columna": col, "orden": orden}
        else:
            valores = args.get("valores")
            valores = [valores] if not isinstance(valores, (list, tuple)) else list(valores)
            nums = pd.to_numeric(df[col], errors="coerce")
            ok = [float(v) for v in valores if _es_numero(v) and bool((nums == float(v)).any())]
            if not ok:
                raise ValueError(f"ningún valor a marcar como vacío aparece en «{col}»")
            args = {"columna": col, "valores": ok}
    elif accion.op == "recortar_atipicos":
        bajo, alto = float(args.get("bajo", 1.0)), float(args.get("alto", 99.0))
        if not (PERCENTIL_BAJO[0] <= bajo <= PERCENTIL_BAJO[1] and PERCENTIL_ALTO[0] <= alto <= PERCENTIL_ALTO[1]):
            raise ValueError("percentiles fuera de rango (bajo 0–5, alto 95–100)")
        args = {"bajo": bajo, "alto": alto}
    return Accion(accion.op, args, accion.origen, accion.motivo)


def _es_numero(v: Any) -> bool:
    try:
        return np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Hallazgo → acción, y descripción en lenguaje del negocio
# ---------------------------------------------------------------------------


def accion_para(h: Hallazgo, decision: str) -> Accion | None:
    """La acción que corresponde a un hallazgo según la decisión (o la respuesta del usuario)."""
    if h.tipo == "nulos_medios" and decision == "excluir":
        return Accion("excluir_columnas", {"columnas": [h.columna]}, h.id)
    if h.tipo == "atipicos" and decision == "recortar":
        return Accion("recortar_atipicos", {"bajo": 1.0, "alto": 99.0}, h.id)
    if h.tipo == "fuga" and decision == "no":  # "¿lo conoces antes?" → no → fuera
        return Accion("excluir_columnas", {"columnas": [h.columna]}, h.id)
    if h.tipo == "centinela" and decision == "sí":
        return Accion("marcar_como_nulo", {"columna": h.columna, "valores": [h.datos["valor"]]}, h.id)
    if h.tipo == "orden" and decision == "sí":
        return Accion("orden_categorias", {"columna": h.columna, "orden": h.datos["orden"]}, h.id)
    return None


def pregunta_negocio(h: Hallazgo, objetivo: str | None) -> str:
    """La pregunta que solo el usuario puede responder, sin jerga técnica."""
    obj = f"«{objetivo}»" if objetivo else "el resultado"
    if h.tipo == "fuga":
        return (f"¿Conoces el valor de «{h.columna}» **antes** de saber {obj}? "
                f"(Si solo se sabe después, el modelo haría trampa usándolo.)")
    if h.tipo == "centinela":
        v = h.datos["valor"]
        v = int(v) if float(v).is_integer() else v
        return f"En «{h.columna}», ¿un valor de **{v}** significa que el dato no se registró?"
    if h.tipo == "orden":
        return f"¿Los valores de «{h.columna}» van en este orden: **{' < '.join(h.datos['orden'])}**?"
    return h.evidencia


def consecuencia(accion: Accion, df: pd.DataFrame) -> str:
    """Qué cambia, con números calculados por código (no por el LLM)."""
    a = accion.args
    if accion.op == "excluir_columnas":
        cols = ", ".join(f"«{c}»" for c in a["columnas"])
        return f"El modelo no usará {cols}."
    if accion.op == "marcar_como_nulo":
        nums = pd.to_numeric(df[a["columna"]], errors="coerce")
        k = int(nums.isin(a["valores"]).sum())
        vals = ", ".join(str(int(v)) if float(v).is_integer() else str(v) for v in a["valores"])
        return (f"{k} valores {vals} de «{a['columna']}» pasan a 'sin dato' y se rellenan con el valor típico "
                "aprendido en entrenamiento.")
    if accion.op == "orden_categorias":
        return f"«{a['columna']}» se usará como escala ordenada ({' < '.join(a['orden'])}) en vez de categorías sueltas."
    if accion.op == "recortar_atipicos":
        return (f"Los valores extremos de las columnas numéricas se limitan a los percentiles {a['bajo']:g}–{a['alto']:g} "
                "de entrenamiento, para que unos pocos casos raros no dominen el aprendizaje.")
    return ""


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------


def aplicar_receta(df: pd.DataFrame, receta: Receta, target: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aplica la receta: devuelve el DataFrame (con cambios fila a fila) y los kwargs para
    ``prepare_tabular``. Las acciones que ya no validan contra este archivo se ignoran."""
    out = df.copy()
    kwargs: dict[str, Any] = {}
    exclude: list[str] = []
    ordinal: dict[str, list[str]] = {}
    for raw in receta.acciones:
        try:
            a = validar(raw, out, target)
        except ValueError:
            continue
        if a.op == "excluir_columnas":
            exclude += [c for c in a.args["columnas"] if c not in exclude]
        elif a.op == "orden_categorias":
            ordinal[a.args["columna"]] = a.args["orden"]
        elif a.op == "recortar_atipicos":
            kwargs["clip_outliers"] = (a.args["bajo"], a.args["alto"])
        elif a.op == "marcar_como_nulo":
            col = a.args["columna"]
            nums = pd.to_numeric(out[col], errors="coerce")
            out.loc[nums.isin(a.args["valores"]), col] = np.nan
    if exclude:
        kwargs["exclude_columns"] = exclude
    if ordinal:
        kwargs["ordinal_orders"] = ordinal
    return out, kwargs
