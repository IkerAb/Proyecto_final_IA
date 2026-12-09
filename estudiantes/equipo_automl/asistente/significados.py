"""Qué significa cada dato que pide un modelo, para cualquier dataset.

Un nombre como ``CAEC`` o ``x_17`` no le dice nada ni a la persona ni a Qwen. El significado se
guarda en la ficha (``entradas[i]["descripcion"]``), viaja dentro del ``.zip`` y la caja de preguntas
se lo pasa a Qwen. Sale de lo que **la persona** escribe o de la documentación que pega:

* líneas ``columna: significado`` se leen con reglas (no necesitan LLM);
* para texto corrido, Qwen busca en la documentación el significado de las columnas que falten.

Qwen no adivina a partir del nombre: con nombres en clave se equivoca y la persona no lo notaría.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from asistente import decision
from uso_red import paquete

MAX_DESCRIPCION = 200
MAX_DOCUMENTACION = 20000  # el contexto de Qwen crece si hace falta

SISTEMA = (
    "Recibes la documentación de un dataset y una lista de columnas. Para cada columna escribe en español "
    "qué significa, en una frase corta (máximo 15 palabras), usando SOLO lo que dice la documentación. "
    "Si la documentación no habla de esa columna, deja la cadena vacía. Devuelve SOLO JSON."
)


def _limpiar(texto: Any) -> str:
    return " ".join(str(texto or "").split())[:MAX_DESCRIPCION]


def leer_lineas(documentacion: str, columnas: list[str]) -> dict[str, str]:
    """``columna: significado`` (también ``=``, ``-``, tabulador, ``|`` o ``,``), una por línea."""
    por_nombre = {c.lower(): c for c in columnas}
    nombres = "|".join(re.escape(c) for c in sorted(columnas, key=len, reverse=True))
    if not nombres:
        return {}
    patron = re.compile(rf"^[\s*•\-|]*[\"'`]?({nombres})[\"'`]?\s*(?:\([^)]*\)\s*)?(?:[:=|,\t]|\s[-–—]\s)\s*(.+)$",
                        re.IGNORECASE)
    out: dict[str, str] = {}
    for linea in (documentacion or "").splitlines():
        m = patron.match(linea.strip())
        if m and (texto := _limpiar(m.group(2).strip(" |"))):
            out.setdefault(por_nombre[m.group(1).lower()], texto)
    return out


def _mencionada(columna: str, documentacion: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(columna)}(?!\w)", documentacion, re.IGNORECASE) is not None


def desde_documentacion(documentacion: str, columnas: list[str]) -> dict[str, str]:
    """Significados que se pueden sacar de ``documentacion``. Las columnas que no menciona quedan fuera."""
    documentacion = (documentacion or "").strip()
    out = leer_lineas(documentacion, columnas)
    faltan = [c for c in columnas if c not in out and _mencionada(c, documentacion)]
    if not faltan or decision.resolve_provider() != "ollama" or not decision.ollama_healthy():
        return out
    esquema = {"type": "object", "properties": {c: {"type": "string"} for c in faltan}, "required": faltan}
    pedido = json.dumps({"documentacion": documentacion[:MAX_DOCUMENTACION], "columnas": faltan}, ensure_ascii=False)
    try:
        respuesta, _ = decision._llamar_ollama(SISTEMA, pedido, esquema, max_tokens=40 * len(faltan) + 100)
    except Exception:  # noqa: BLE001 - sin Qwen queda lo leído con reglas
        return out
    for c in faltan:
        if texto := _limpiar(respuesta.get(c)):
            out[c] = texto
    return out


def actuales(predictor: Any) -> dict[str, str]:
    """Devuelve el mapa columna -> significado guardado en la ficha del modelo."""
    return {e["nombre"]: e.get("descripcion", "") for e in predictor.ficha.get("entradas", [])}


def guardar(predictor: Any, significados: dict[str, str], biblioteca_dir: str | Path) -> Path | None:
    """Pone los significados en la ficha. Si el modelo vino de un ``.zip``, lo deja en la biblioteca.

    Devuelve la ruta guardada, o ``None`` si el cambio solo vale para esta sesión.
    """
    for e in predictor.ficha.get("entradas", []):
        texto = _limpiar(significados.get(e["nombre"]))
        if texto:
            e["descripcion"] = texto
        else:
            e.pop("descripcion", None)
    origen = getattr(predictor, "ruta", None)
    if origen is None or origen.suffix.lower() != ".zip" or not origen.is_file():
        return None
    destino = Path(biblioteca_dir) / origen.name
    if destino.resolve() != origen.resolve():
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origen, destino)
    paquete.reemplazar_ficha(destino, predictor.ficha)
    predictor.ruta = destino
    return destino
