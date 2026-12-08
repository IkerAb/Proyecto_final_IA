"""Búsqueda ampliada de datasets públicos (Hugging Face, OpenML, Universidades, Wikipedia y URL)."""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
from typing import Any

import numpy as np
import pandas as pd

from enriquecimiento.diagnostico import norm_texto
from enriquecimiento import fuentes
from enriquecimiento.fuentes import CacheDisco, FetcherFn, FuenteError

_ES_STOPWORDS = frozenset({
    "de", "del", "la", "las", "el", "los", "por", "para", "con", "sin", "en", "sobre",
    "un", "una", "unos", "unas", "y", "o", "a", "al", "datos", "dataset", "tabla", "datasets",
    "the", "of", "by", "for", "and", "or", "in", "with", "data",
})

_ES_EN_MAP: dict[str, tuple[str, ...]] = {
    "enfermedad": ("disease", "health"),
    "enfermedades": ("disease", "health"),
    "pais": ("country",),
    "paises": ("country",),
    "salud": ("health",),
    "corazon": ("heart",),
    "cardiaco": ("heart", "cardiovascular"),
    "cardiacas": ("heart", "cardiovascular"),
    "cardiovascular": ("cardiovascular",),
    "cancer": ("cancer",),
    "diabetes": ("diabetes",),
    "mortalidad": ("mortality", "death"),
    "muertes": ("death", "mortality"),
    "esperanza": ("expectancy",),
    "vida": ("life",),
    "vivienda": ("housing",),
    "casas": ("housing",),
    "clima": ("climate", "weather"),
    "temperatura": ("temperature", "climate"),
    "economia": ("economy", "gdp"),
    "pib": ("gdp",),
    "banco": ("bank",),
    "credito": ("credit",),
    "prestamo": ("loan",),
    "fraude": ("fraud",),
    "vino": ("wine",),
    "clientes": ("customer", "churn"),
    "educacion": ("education",),
    "poblacion": ("population",),
    "energia": ("energy",),
    "contaminacion": ("pollution",),
    "salario": ("income", "salary"),
    "ingresos": ("income",),
    "obesidad": ("obesity",),
    "autos": ("car", "auto"),
    "coches": ("car", "auto"),
    "peliculas": ("movie",),
    "ventas": ("sales",),
    "agricultura": ("agriculture",),
    "desempleo": ("unemployment",),
    "pobreza": ("poverty",),
    "vacuna": ("vaccine",),
    "vacunas": ("vaccine",),
    "infeccion": ("infection",),
    "hospital": ("hospital",),
}


def expandir_consulta_en(consulta: str) -> tuple[str, list[str]]:
    """Convierte consultas en español a términos en inglés útiles para APIs científicas y de ML."""
    tokens_raw = [t for t in re.split(r"[^a-z0-9]+", norm_texto(consulta)) if t]
    en_tokens: list[str] = []
    vistas: set[str] = set()
    for tok in tokens_raw:
        if tok in _ES_STOPWORDS or len(tok) < 2:
            continue
        mapped = _ES_EN_MAP.get(tok, (tok,))
        for m in mapped:
            if m not in vistas:
                vistas.add(m)
                en_tokens.append(m)
    if not en_tokens:
        en_tokens = [t for t in tokens_raw if len(t) >= 2]
    en_tokens = en_tokens[:4]
    return " ".join(en_tokens), en_tokens


def parse_arff(texto: str, *, max_filas: int = 5000) -> pd.DataFrame:
    """Parser ARFF sin dependencias externas con coerción numérica y manejo de ``?``."""
    cols: list[str] = []
    data_lines: list[str] = []
    in_data = False

    for raw_line in (texto or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            low = line.lower()
            if low.startswith("@attribute"):
                rest = line[len("@attribute"):].strip()
                if rest.startswith(("'", '"')):
                    q = rest[0]
                    end_q = rest.find(q, 1)
                    col_name = rest[1:end_q] if end_q > 0 else rest[1:]
                else:
                    col_name = rest.split(None, 1)[0]
                cols.append(col_name.strip() or f"col_{len(cols)}")
            elif low.startswith("@data"):
                in_data = True
        else:
            data_lines.append(line)
            if len(data_lines) >= max_filas:
                break

    if not cols or not data_lines:
        raise FuenteError("El archivo ARFF no contiene columnas o filas de datos válidas.")

    rows: list[list[Any]] = []
    reader = csv.reader(io.StringIO("\n".join(data_lines)))
    for row in reader:
        if not row:
            continue
        if len(row) < len(cols):
            row = [*row, *([""] * (len(cols) - len(row)))]
        elif len(row) > len(cols):
            row = row[:len(cols)]
        norm_row = [np.nan if str(v).strip() in ("?", "") else str(v).strip() for v in row]
        rows.append(norm_row)

    df = pd.DataFrame(rows, columns=cols)
    for col in df.columns:
        non_na = df[col].dropna()
        if non_na.empty:
            continue
        num = pd.to_numeric(non_na, errors="coerce")
        if float(num.notna().mean()) >= 0.90:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return fuentes._limpiar_tabla_web(df)


def _fetch_json(
    url: str,
    *,
    namespace: str,
    cache: CacheDisco | None,
    fetcher: FetcherFn | None,
    timeout: float,
) -> Any:
    body, _, _ = fuentes._descargar_texto(url, namespace=namespace, cache=cache, fetcher=fetcher, timeout=timeout)
    try:
        return json.loads(body)
    except ValueError as exc:
        raise FuenteError(f"Respuesta JSON inválida en '{url}'.") from exc


def buscar_uci(
    consulta: str,
    *,
    limite: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Busca datasets tabulares en el repositorio UCI (UC Irvine)."""
    _, tokens = expandir_consulta_en(consulta)
    if not tokens:
        return []

    vistos: dict[int, str] = {}
    for tok in tokens[:3]:
        search_url = f"https://archive.ics.uci.edu/api/datasets/list?search={urllib.parse.quote(tok)}"
        try:
            payload = _fetch_json(search_url, namespace="uci_list", cache=cache, fetcher=fetcher, timeout=timeout)
        except FuenteError:
            continue
        for entry in (payload.get("data") or []):
            did = entry.get("id")
            if isinstance(did, int) and did not in vistos:
                vistos[did] = str(entry.get("name") or f"UCI {did}").strip()
                if len(vistos) >= limite + 3:
                    break
        if len(vistos) >= limite + 3:
            break

    items: list[dict[str, Any]] = []
    for did, fallback_name in list(vistos.items()):
        if len(items) >= limite:
            break
        meta_url = f"https://archive.ics.uci.edu/api/dataset?id={did}"
        try:
            meta_payload = _fetch_json(meta_url, namespace="uci_meta", cache=cache, fetcher=fetcher, timeout=timeout)
        except FuenteError:
            continue
        data = meta_payload.get("data") or {}
        data_url = str(data.get("data_url") or "").strip()
        if not data_url:
            continue
        title = str(data.get("name") or fallback_name).strip()
        repo_url = str(data.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{did}").strip()
        filas = data.get("num_instances")
        cols = data.get("num_features")
        dims = (
            f"{int(filas)}×{int(cols)}"
            if isinstance(filas, (int, float)) and isinstance(cols, (int, float)) and filas > 0 and cols > 0
            else "CSV público"
        )
        items.append(
            {
                "id": f"uci_{did}",
                "fuente": "UCI (UC Irvine)",
                "tipo": "uci_csv",
                "titulo": title,
                "url": repo_url,
                "download_url": data_url,
                "filas": int(filas) if isinstance(filas, (int, float)) else 0,
                "columnas": int(cols) if isinstance(cols, (int, float)) else 0,
                "etiqueta": f"[UCI · UC Irvine] {title} ({dims})",
            }
        )
    return items


def buscar_owid(
    consulta: str,
    *,
    limite: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Busca indicadores por país/año en Our World in Data (Oxford Martin School)."""
    q_en, _ = expandir_consulta_en(consulta)
    q_use = q_en or (consulta or "").strip()
    if not q_use:
        return []

    url = (
        "https://ourworldindata.org/api/search"
        f"?q={urllib.parse.quote(q_use)}&type=charts&hitsPerPage={int(max(1, limite))}"
    )
    payload = _fetch_json(url, namespace="owid_search", cache=cache, fetcher=fetcher, timeout=timeout)
    items: list[dict[str, Any]] = []
    for hit in (payload.get("results") or [])[:limite]:
        slug = str(hit.get("slug") or "").strip()
        title = str(hit.get("title") or slug).strip()
        if not slug:
            continue
        items.append(
            {
                "id": f"owid_{len(items)}_{slug[:24]}",
                "fuente": "Oxford · OWID",
                "tipo": "csv_url",
                "titulo": title,
                "url": f"https://ourworldindata.org/grapher/{slug}",
                "download_url": f"https://ourworldindata.org/grapher/{slug}.csv",
                "filas": 200,
                "columnas": 4,
                "etiqueta": f"[Oxford · OWID] {title} (serie país/año CSV)",
            }
        )
    return items


def buscar_openml(
    consulta: str,
    *,
    limite: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Busca datasets activos tabulares en OpenML por nombre o etiqueta."""
    _, tokens = expandir_consulta_en(consulta)
    if not tokens:
        return []

    candidatos: dict[int, dict[str, Any]] = {}
    for tok in tokens[:3]:
        q_tok = urllib.parse.quote(tok)
        for endpoint in (
            f"https://www.openml.org/api/v1/json/data/list/data_name/{q_tok}/status/active/limit/6",
            f"https://www.openml.org/api/v1/json/data/list/tag/{q_tok}/status/active/limit/6",
        ):
            try:
                payload = _fetch_json(endpoint, namespace="openml_search", cache=cache, fetcher=fetcher, timeout=timeout)
            except FuenteError:
                continue
            ds_list = ((payload.get("data") or {}).get("dataset") or []) if isinstance(payload, dict) else []
            for entry in ds_list:
                did = entry.get("did")
                if not isinstance(did, int) or did in candidatos:
                    continue
                quals = {q.get("name"): q.get("value") for q in (entry.get("quality") or []) if isinstance(q, dict)}
                try:
                    n_rows = int(float(quals.get("NumberOfInstances") or 0))
                except (TypeError, ValueError):
                    n_rows = 0
                try:
                    n_cols = int(float(quals.get("NumberOfFeatures") or 0))
                except (TypeError, ValueError):
                    n_cols = 0
                if n_rows and (n_rows < 10 or n_rows > 50000):
                    continue
                if n_cols and (n_cols < 2 or n_cols > 200):
                    continue
                candidatos[did] = {
                    "did": did,
                    "name": str(entry.get("name") or f"openml_{did}").strip(),
                    "filas": n_rows,
                    "columnas": n_cols,
                }
                if len(candidatos) >= limite * 2:
                    break
        if len(candidatos) >= limite * 2:
            break

    ordenados = sorted(candidatos.values(), key=lambda x: (x["columnas"] >= 3, x["filas"]), reverse=True)[:limite]
    return [
        {
            "id": f"openml_{d['did']}",
            "fuente": "OpenML",
            "tipo": "openml",
            "did": d["did"],
            "titulo": d["name"],
            "url": f"https://www.openml.org/d/{d['did']}",
            "filas": d["filas"],
            "columnas": d["columnas"],
            "etiqueta": (
                f"[OpenML] {d['name']} ({d['filas']}×{d['columnas']})"
                if d["filas"] and d["columnas"]
                else f"[OpenML] {d['name']} (#{d['did']})"
            ),
        }
        for d in ordenados
    ]


def buscar_huggingface(
    consulta: str,
    *,
    limite: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Busca datasets abiertos tabulares en Hugging Face Hub."""
    q_en, _ = expandir_consulta_en(consulta)
    q_use = q_en or (consulta or "").strip()
    if not q_use:
        return []

    urls = [
        "https://huggingface.co/api/datasets"
        f"?search={urllib.parse.quote(q_use)}&filter=modality:tabular&limit={int(limite * 2)}&sort=downloads&direction=-1",
        "https://huggingface.co/api/datasets"
        f"?search={urllib.parse.quote(q_use)}&limit={int(limite * 2)}&sort=downloads&direction=-1",
    ]
    raw_hits: list[dict[str, Any]] = []
    for url in urls:
        try:
            payload = _fetch_json(url, namespace="hf_search", cache=cache, fetcher=fetcher, timeout=timeout)
        except FuenteError:
            continue
        if isinstance(payload, list):
            abiertos = [
                h for h in payload
                if isinstance(h, dict) and not h.get("gated") and not h.get("private") and not h.get("disabled")
            ]
            if abiertos:
                raw_hits = abiertos
                break

    items: list[dict[str, Any]] = []
    for hit in raw_hits[:limite]:
        ds_id = str(hit.get("id") or "").strip()
        if not ds_id:
            continue
        dls = int(hit.get("downloads") or 0)
        items.append(
            {
                "id": f"hf_{len(items)}",
                "fuente": "Hugging Face",
                "tipo": "huggingface",
                "dataset_id": ds_id,
                "titulo": ds_id,
                "url": f"https://huggingface.co/datasets/{ds_id}",
                "filas": 100,
                "columnas": 4,
                "downloads": dls,
                "etiqueta": f"[Hugging Face] {ds_id} ({dls:,} descargas)",
            }
        )
    return items


def puntuar_item_ml(item: dict[str, Any]) -> float:
    """Puntúa aptitud para ML: prioriza catálogos tabulares reales y múltiples variables."""
    fuente = str(item.get("fuente") or "")
    base = {
        "UCI (UC Irvine)": 120.0,
        "OpenML": 115.0,
        "Oxford · OWID": 105.0,
        "Hugging Face": 100.0,
    }.get(fuente, 20.0)
    filas = min(int(item.get("filas") or 0), 5000)
    cols = min(int(item.get("columnas") or 0), 50)
    score = base + (filas ** 0.5) * 1.5 + cols * 4.0
    if cols >= 3 and filas >= 30:
        score += 35.0
    df = item.get("df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        num_cols = sum(1 for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
        score += min(num_cols, 10) * 6.0
    return score


def _buscar_wikipedia_bilingue(
    consulta: str,
    *,
    limite_paginas: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    q_es = (consulta or "").strip()
    q_en, _ = expandir_consulta_en(q_es)
    encontradas: list[dict[str, Any]] = []
    vistas_urls: set[str] = set()

    busquedas: list[tuple[str, str]] = [("es", q_es)]
    if q_en and q_en != norm_texto(q_es):
        busquedas.append(("en", q_en))

    for idioma, query in busquedas:
        try:
            tbls = fuentes.buscar_tablas_web(
                query,
                modo="wikipedia",
                idioma=idioma,
                limite_paginas=limite_paginas,
                cache=cache,
                fetcher=fetcher,
                timeout=timeout,
            )
        except FuenteError:
            tbls = []
        for item in tbls:
            key = f"{item.get('url')}::{item.get('filas')}::{item.get('columnas')}"
            if key in vistas_urls:
                continue
            vistas_urls.add(key)
            copy_item = dict(item)
            copy_item["id"] = f"wiki_{len(encontradas)}"
            copy_item["fuente"] = f"Wikipedia ({idioma.upper()})"
            copy_item["etiqueta"] = f"[Wikipedia · {idioma.upper()}] {item.get('etiqueta', item.get('titulo'))}"
            encontradas.append(copy_item)

    encontradas.sort(key=puntuar_item_ml, reverse=True)
    return encontradas


def buscar_datasets_web(
    consulta_o_url: str,
    *,
    modo: str = "auto",
    limite_por_fuente: int = 4,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Busca datasets en Hugging Face, OpenML, Universidades (UCI/Oxford), Wikipedia o URL directa."""
    texto_in = (consulta_o_url or "").strip()
    if not texto_in:
        raise ValueError("Escribe un tema para buscar o pega una URL pública.")

    cache_obj = cache if cache is not None else CacheDisco()
    if modo == "url" or texto_in.lower().startswith(("http://", "https://")):
        items = fuentes.buscar_tablas_web(texto_in, modo="url", cache=cache_obj, fetcher=fetcher, timeout=timeout)
        for it in items:
            it.setdefault("fuente", "URL pública")
        return items

    if modo == "wikipedia":
        return _buscar_wikipedia_bilingue(
            texto_in, limite_paginas=max(3, limite_por_fuente), cache=cache_obj, fetcher=fetcher, timeout=timeout
        )

    if modo == "huggingface":
        return buscar_huggingface(texto_in, limite=limite_por_fuente, cache=cache_obj, fetcher=fetcher, timeout=timeout)

    if modo == "openml":
        return buscar_openml(texto_in, limite=limite_por_fuente, cache=cache_obj, fetcher=fetcher, timeout=timeout)

    if modo == "universidades":
        out: list[dict[str, Any]] = []
        for fn in (buscar_uci, buscar_owid):
            try:
                out.extend(fn(texto_in, limite=limite_por_fuente, cache=cache_obj, fetcher=fetcher, timeout=timeout))
            except FuenteError:
                pass
        out.sort(key=puntuar_item_ml, reverse=True)
        return out

    # modo == "auto": consulta múltiples repositorios con aislamiento de errores
    todos: list[dict[str, Any]] = []
    for fn in (buscar_uci, buscar_owid, buscar_openml, buscar_huggingface):
        try:
            todos.extend(fn(texto_in, limite=limite_por_fuente, cache=cache_obj, fetcher=fetcher, timeout=timeout))
        except FuenteError:
            pass

    if len(todos) < 3:
        try:
            todos.extend(
                _buscar_wikipedia_bilingue(
                    texto_in, limite_paginas=3, cache=cache_obj, fetcher=fetcher, timeout=timeout
                )[:limite_por_fuente]
            )
        except FuenteError:
            pass

    todos.sort(key=puntuar_item_ml, reverse=True)
    return todos


def _leer_csv_seguro(body: str, *, max_filas: int) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(body), sep=None, engine="python", nrows=max_filas)
    if len(df) < 3 or df.shape[1] < 2:
        raise FuenteError("El dataset descargado tiene muy pocas filas o columnas útiles.")
    return fuentes._limpiar_tabla_web(df)


def descargar_dataset_web(
    item: dict[str, Any],
    *,
    max_filas: int = 5000,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 20.0,
) -> tuple[pd.DataFrame, str | None]:
    """Descarga bajo demanda el dataset elegido y devuelve ``(DataFrame, default_target)``."""
    cache_obj = cache if cache is not None else CacheDisco()
    existing_df = item.get("df")
    if isinstance(existing_df, pd.DataFrame):
        return existing_df.head(max_filas).copy(), item.get("default_target")

    tipo = str(item.get("tipo") or "")
    if tipo in ("uci_csv", "csv_url"):
        dl_url = fuentes.validar_url_publica(str(item.get("download_url") or ""))
        body, _, _ = fuentes._descargar_texto(dl_url, namespace="web_csv", cache=cache_obj, fetcher=fetcher, timeout=timeout)
        return _leer_csv_seguro(body, max_filas=max_filas), None

    if tipo == "openml":
        did = item.get("did")
        meta = _fetch_json(
            f"https://www.openml.org/api/v1/json/data/{did}",
            namespace="openml_meta",
            cache=cache_obj,
            fetcher=fetcher,
            timeout=timeout,
        )
        desc = meta.get("data_set_description") or {}
        dl_url = fuentes.validar_url_publica(str(desc.get("url") or ""))
        default_tgt = desc.get("default_target_attribute")
        default_tgt = str(default_tgt).strip() if default_tgt else None
        body, _, _ = fuentes._descargar_texto(dl_url, namespace="openml_data", cache=cache_obj, fetcher=fetcher, timeout=timeout)
        if dl_url.lower().endswith(".csv") and "@attribute" not in body[:400].lower():
            return _leer_csv_seguro(body, max_filas=max_filas), default_tgt
        return parse_arff(body, max_filas=max_filas), default_tgt

    if tipo == "huggingface":
        ds_id = str(item.get("dataset_id") or item.get("titulo") or "").strip()
        splits_payload = _fetch_json(
            f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(ds_id)}",
            namespace="hf_splits",
            cache=cache_obj,
            fetcher=fetcher,
            timeout=timeout,
        )
        splits = splits_payload.get("splits") or []
        if not splits:
            raise FuenteError(f"Hugging Face no devolvió particiones públicas para '{ds_id}'.")
        elegido = next((s for s in splits if s.get("split") == "train"), splits[0])
        cfg = str(elegido.get("config") or "default")
        spl = str(elegido.get("split") or "train")

        cap = min(int(max_filas), 300)
        rows_out: list[dict[str, Any]] = []
        offset = 0
        while offset < cap:
            batch_len = min(100, cap - offset)
            rows_url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={urllib.parse.quote(ds_id)}"
                f"&config={urllib.parse.quote(cfg)}"
                f"&split={urllib.parse.quote(spl)}"
                f"&offset={offset}&length={batch_len}"
            )
            payload = _fetch_json(rows_url, namespace="hf_rows", cache=cache_obj, fetcher=fetcher, timeout=timeout)
            chunk = payload.get("rows") or []
            if not chunk:
                break
            for entry in chunk:
                row_obj = entry.get("row") if isinstance(entry, dict) else None
                if isinstance(row_obj, dict):
                    escalares = {
                        k: v for k, v in row_obj.items()
                        if v is None or isinstance(v, (str, int, float, bool))
                    }
                    if escalares:
                        rows_out.append(escalares)
            if len(chunk) < batch_len:
                break
            offset += batch_len

        df = pd.DataFrame(rows_out)
        if len(df) < 3 or df.shape[1] < 2:
            raise FuenteError("Este dataset de Hugging Face no contiene suficientes columnas tabulares escalares.")
        return fuentes._limpiar_tabla_web(df), None

    raise FuenteError(f"Tipo de fuente web no soportado: '{tipo}'.")


__all__ = [
    "buscar_datasets_web",
    "buscar_huggingface",
    "buscar_openml",
    "buscar_owid",
    "buscar_uci",
    "descargar_dataset_web",
    "expandir_consulta_en",
    "parse_arff",
    "puntuar_item_ml",
]
