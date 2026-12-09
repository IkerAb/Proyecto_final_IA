"""Biblioteca persistente de redes entrenadas (``.zip`` + ``catalogo.json``).

Guarda cada modelo entrenado en ``checkpoints/biblioteca/`` para que siga disponible al recargar
la página o reiniciar el contenedor Docker, sin reentrenar ni volver a subir el dataset.
"""

from __future__ import annotations

import json
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from uso_red import paquete
from uso_red.predictor import Predictor, _fmt

DEFAULT_BIBLIOTECA_DIR = Path(__file__).resolve().parents[1] / "checkpoints" / "biblioteca"
CATALOGO_NOMBRE = "catalogo.json"
BIBLIOTECA_COLUMNS = ["fecha", "modelo", "tarea", "objetivo", "origen", "métrica test"]


def _dir(directorio: str | Path | None) -> Path:
    return Path(directorio) if directorio is not None else DEFAULT_BIBLIOTECA_DIR


def _resolver_zip(id_o_ruta: str, root: Path) -> Path:
    if not id_o_ruta:
        raise ValueError("Elige primero una red guardada.")
    root_res = root.resolve()
    cand = Path(id_o_ruta)
    if not cand.is_absolute():
        cand = root / cand
    if not cand.exists() or cand.suffix.lower() != ".zip":
        # Buscar también por id en el catálogo
        for item in _leer_catalogo(root):
            if item.get("id") == id_o_ruta:
                cand = root / str(item.get("archivo") or "")
                break
    cand_res = cand.resolve()
    if not cand_res.is_relative_to(root_res):
        raise ValueError("Ruta de modelo no permitida fuera de la biblioteca.")
    if not cand_res.is_file():
        raise FileNotFoundError(f"No existe el paquete guardado: {cand_res.name}")
    return cand_res


def _leer_ficha_zip(zip_path: Path) -> dict[str, Any] | None:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            if paquete.NOMBRE_FICHA not in zf.namelist():
                return None
            return json.loads(zf.read(paquete.NOMBRE_FICHA).decode("utf-8"))
    except (OSError, ValueError, zipfile.BadZipFile):
        return None


def _leer_catalogo(root: Path) -> list[dict[str, Any]]:
    cat_path = root / CATALOGO_NOMBRE
    if not cat_path.is_file():
        return []
    try:
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        return list(data) if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _escribir_catalogo(root: Path, entradas: list[dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cat_path = root / CATALOGO_NOMBRE
    tmp = root / f"{CATALOGO_NOMBRE}.tmp"
    tmp.write_text(json.dumps(entradas, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cat_path)


def _entrada_desde_ficha(
    ficha: dict[str, Any],
    archivo: str,
    *,
    origen: str = "manual",
    entry_id: str | None = None,
) -> dict[str, Any]:
    mt = ficha.get("metricas_test") or {}
    principal = mt.get("principal") or []
    if isinstance(principal, (list, tuple)) and len(principal) == 2 and principal[1] is not None:
        m_name = str(principal[0])
        m_val = (
            f"{float(principal[1]) * 100:.1f}%"
            if m_name.lower() in ("accuracy", "top3_accuracy")
            else _fmt(principal[1])
        )
        metrica_txt = f"{m_name} = {m_val}"
    else:
        metrica_txt = "sin evaluar"
    creado = str(ficha.get("creado") or datetime.now().isoformat(timespec="seconds"))
    return {
        "id": entry_id or Path(archivo).stem,
        "archivo": archivo,
        "creado": creado,
        "nombre": str(ficha.get("nombre") or "modelo"),
        "tipo": str(ficha.get("tipo") or "tabular"),
        "tarea": str(ficha.get("tarea") or "classification"),
        "objetivo": str(ficha.get("objetivo") or "—"),
        "origen": str(origen or "manual"),
        "metrica_txt": metrica_txt,
        "n_entradas": len(ficha.get("entradas") or []),
    }


def guardar_modelo(
    bundle: Any,
    result: Any,
    *,
    engine: Any = None,
    origen: str = "manual",
    directorio: str | Path | None = None,
    nombre: str | None = None,
    ficha: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exporta ``bundle + result`` a un ``.zip`` persistente y lo registra en ``catalogo.json``."""
    root = _dir(directorio)
    root.mkdir(parents=True, exist_ok=True)
    base_name = nombre or (bundle.report.get("dataset") if hasattr(bundle, "report") else None) or bundle.target or "modelo"
    slug = re.sub(r"[^0-9A-Za-z]+", "_", str(base_name)).strip("_").lower() or "modelo"
    uid = uuid.uuid4().hex[:6]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archivo = f"modelo_{slug[:32]}_{stamp}_{uid}.zip"
    destino = root / archivo

    paquete.exportar(
        bundle,
        result.checkpoint_path,
        destino,
        model=result.model,
        engine=engine,
        nombre=nombre,
        ficha=ficha,
    )
    ficha_res = ficha if ficha is not None else (_leer_ficha_zip(destino) or {})
    entrada = _entrada_desde_ficha(ficha_res, archivo, origen=origen, entry_id=f"{stamp}_{uid}")

    catalogo = [e for e in _leer_catalogo(root) if (root / str(e.get("archivo") or "")).is_file()]
    catalogo.insert(0, entrada)
    _escribir_catalogo(root, catalogo)
    return {**entrada, "ruta_zip": str(destino)}


def listar_modelos(directorio: str | Path | None = None) -> list[dict[str, Any]]:
    """Lista las redes guardadas disponibles en disco (más reciente primero)."""
    root = _dir(directorio)
    if not root.exists():
        return []
    catalogo = _leer_catalogo(root)
    validas: list[dict[str, Any]] = []
    vistas: set[str] = set()
    for item in catalogo:
        arch = str(item.get("archivo") or "")
        p = root / arch
        if arch and p.is_file() and arch not in vistas:
            vistas.add(arch)
            validas.append({**item, "ruta_zip": str(p)})

    # Descubrir también .zip copiados manualmente dentro de checkpoints/biblioteca/
    descubiertos = False
    for p in sorted(root.glob("*.zip"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name in vistas:
            continue
        ficha = _leer_ficha_zip(p)
        if ficha is None:
            continue
        entrada = _entrada_desde_ficha(ficha, p.name, origen="importado", entry_id=p.stem)
        validas.append({**entrada, "ruta_zip": str(p)})
        vistas.add(p.name)
        descubiertos = True

    if descubiertos or len(validas) != len(catalogo):
        _escribir_catalogo(root, [{k: v for k, v in e.items() if k != "ruta_zip"} for e in validas])
    return validas


def tabla_modelos(directorio: str | Path | None = None) -> pd.DataFrame:
    """Devuelve un DataFrame legible con el historial de redes persistidas."""
    items = listar_modelos(directorio)
    rows = [
        {
            "fecha": str(e.get("creado") or "")[:16].replace("T", " "),
            "modelo": e.get("nombre"),
            "tarea": "clasificación" if e.get("tarea") == "classification" else "regresión",
            "objetivo": e.get("objetivo"),
            "origen": e.get("origen"),
            "métrica test": e.get("metrica_txt"),
        }
        for e in items
    ]
    return pd.DataFrame(rows, columns=BIBLIOTECA_COLUMNS)


def opciones_dropdown(directorio: str | Path | None = None) -> list[tuple[str, str]]:
    """Opciones ``(etiqueta, archivo_zip)`` para el selector en la pestaña ``4 · Usar red``."""
    out: list[tuple[str, str]] = []
    for e in listar_modelos(directorio):
        fecha = str(e.get("creado") or "")[:16].replace("T", " ")
        label = (
            f"{e.get('nombre')} → {e.get('objetivo')} "
            f"[{e.get('origen')} · {e.get('metrica_txt')} · {fecha}]"
        )
        out.append((label, str(e.get("archivo"))))
    return out


def cargar_modelo(
    id_o_ruta: str,
    *,
    engine: Any = None,
    directorio: str | Path | None = None,
) -> Predictor:
    """Carga una red guardada desde la biblioteca sin reentrenar ni requerir sesión previa."""
    root = _dir(directorio)
    zip_path = _resolver_zip(id_o_ruta, root)
    return Predictor.desde_paquete(zip_path, engine=engine)


def eliminar_modelo(
    id_o_ruta: str,
    *,
    directorio: str | Path | None = None,
) -> bool:
    """Elimina una red guardada de la biblioteca (archivo ``.zip`` y entrada en catálogo)."""
    root = _dir(directorio)
    zip_path = _resolver_zip(id_o_ruta, root)
    archivo = zip_path.name
    zip_path.unlink(missing_ok=True)
    catalogo = [e for e in _leer_catalogo(root) if str(e.get("archivo") or "") != archivo]
    _escribir_catalogo(root, catalogo)
    return True
