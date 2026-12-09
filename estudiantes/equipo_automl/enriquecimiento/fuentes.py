"""Nodos Fetch y Parse (patrón ScrapeGraphAI ligero) sin dependencias externas.

Incluye:
- Validación anti-SSRF (solo ``http``/``https`` públicos; bloquea localhost, IPs privadas y metadata).
- Detección de bloqueos 401/403/429 y señales de CAPTCHA/anti-bot sin evadirlos.
- Caché en disco con TTL y contadores hits/misses.
- Parser HTML en biblioteca estándar que limpia scripts/estilos y extrae texto, infobox y tablas.
- Conectores a Wikipedia (API pública) y URLs públicas indicadas por el usuario.
"""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from enriquecimiento.diagnostico import norm_texto

MAX_DOWNLOAD_BYTES = 2_000_000
MAX_TEXTO_CHARS = 12_000
DEFAULT_TTL_SECONDS = 86_400
USER_AGENT = "AutoMLHarness-Edu/1.0 (+https://github.com/IkerAb/Proyecto_final_IA)"

FetcherFn = Callable[[str, float], tuple[int, str, str]]
# Firma esperada de fetcher inyectable: (url, timeout) -> (status_code, content_type, body_text)

_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".localdomain")
_ANTIBOT_MARKERS = (
    "verify you are human",
    "cf-challenge",
    "cloudflare turnstile",
    "attention required! | cloudflare",
    "g-recaptcha",
    "h-captcha",
    "hcaptcha.com/1/api.js",
    "recaptcha/api.js",
    "just a moment...",
    "access denied |",
)
_DISAMBIG_MARKERS = (
    "mw-disambig",
    "puede referirse a",
    "pueden referirse a",
    "may refer to",
    "disambiguation)",
    "(desambiguacion)",
)


class FuenteError(RuntimeError):
    """Error al consultar o interpretar una fuente web pública."""


class FuenteBloqueadaError(FuenteError):
    """La fuente devolvió HTTP 401/403/429 o un reto CAPTCHA/anti-bot."""


@dataclass
class DocumentoWeb:
    """Representación normalizada de una página web o tabla pública descargada."""

    url: str
    titulo: str
    texto: str
    infobox: dict[str, str] = field(default_factory=dict)
    tablas: list[pd.DataFrame] = field(default_factory=list)
    tipo_pagina: str = "standard"  # "standard" | "disambiguation"
    origen: str = "url_publica"
    desde_cache: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        """Serializa el documento web y sus tablas para persistencia en disco."""
        return {
            "url": self.url,
            "titulo": self.titulo,
            "texto": self.texto,
            "infobox": self.infobox,
            "tablas": [{"columns": [str(c) for c in t.columns], "rows": t.to_dict(orient="records")} for t in self.tablas],
            "tipo_pagina": self.tipo_pagina,
            "origen": self.origen,
        }

    @classmethod
    def from_cache_dict(cls, data: dict[str, Any]) -> "DocumentoWeb":
        """Reconstruye un ``DocumentoWeb`` desde el caché JSON."""
        tablas = []
        for t in data.get("tablas") or []:
            df_t = pd.DataFrame(t.get("rows") or [])
            if t.get("columns") and df_t.empty:
                df_t = pd.DataFrame(columns=t["columns"])
            tablas.append(df_t)
        return cls(
            url=str(data.get("url") or ""),
            titulo=str(data.get("titulo") or ""),
            texto=str(data.get("texto") or ""),
            infobox={str(k): str(v) for k, v in (data.get("infobox") or {}).items()},
            tablas=tablas,
            tipo_pagina=str(data.get("tipo_pagina") or "standard"),
            origen=str(data.get("origen") or "url_publica"),
            desde_cache=True,
        )


def _ip_prohibida(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validar_url_publica(url: str) -> str:
    """Valida esquema http(s) y rechaza hosts locales, privados o de metadata (anti-SSRF)."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("La URL pública está vacía.")
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Esquema no permitido ({scheme or 'vacío'}); solo se permite http:// o https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("La URL no contiene un hostname válido.")
    if host in {"localhost", "0.0.0.0"} or any(host.endswith(suf) for suf in _BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Host interno/local bloqueado por seguridad: '{host}'.")

    # 1) Si es IP literal, validar directo sin DNS
    try:
        if _ip_prohibida(host):
            raise ValueError(f"Dirección IP privada o reservada bloqueada: '{host}'.")
    except ValueError as exc:
        # Si ValueError vino de _ip_prohibida, re-lanzar; si no era IP literal, revisar DNS si hay resolución
        if "bloqueada" in str(exc):
            raise
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        except OSError:
            infos = []  # Entorno offline/sandbox con fetcher simulado
        for info in infos:
            ip_resuelta = info[4][0]
            if _ip_prohibida(ip_resuelta):
                raise ValueError(f"El host '{host}' resuelve a una IP privada o reservada ({ip_resuelta}).")
    return raw


def detectar_bloqueo_antibot(status_code: int | None, contenido: str = "") -> None:
    """Lanza ``FuenteBloqueadaError`` ante 401/403/429 o retos CAPTCHA sin intentar evadirlos."""
    if status_code in (401, 403, 429):
        raise FuenteBloqueadaError(
            f"Acceso rechazado por el servidor (HTTP {status_code}). No se eluden controles de acceso."
        )
    low = (contenido or "").lower()
    for marker in _ANTIBOT_MARKERS:
        if marker in low:
            raise FuenteBloqueadaError(
                f"La página requiere verificación humana / anti-bot ('{marker}'); usa otra fuente pública o un CSV local."
            )


class CacheDisco:
    """Caché JSON simple en disco con TTL y contadores para evitar descargas repetidas."""

    def __init__(self, cache_dir: Path | str | None = None, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self.root = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "automl_enriquecimiento_cache"
        self.ttl_seconds = int(ttl_seconds)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def _path(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha256(f"{namespace}::{key}".encode("utf-8")).hexdigest()
        return self.root / f"{namespace}_{digest}.json"

    def _bump_miss(self) -> None:
        with self._lock:
            self.misses += 1

    def _bump_hit(self) -> None:
        with self._lock:
            self.hits += 1

    def get(self, namespace: str, key: str) -> Any | None:
        """Recupera un valor vigente del caché o registra un fallo (miss)."""
        p = self._path(namespace, key)
        if not p.exists():
            self._bump_miss()
            return None
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._bump_miss()
            return None
        ts = float(blob.get("ts") or 0)
        if self.ttl_seconds > 0 and (time.time() - ts) > self.ttl_seconds:
            self._bump_miss()
            return None
        self._bump_hit()
        return blob.get("payload")

    def set(self, namespace: str, key: str, payload: Any) -> None:
        """Almacena un valor en caché de forma atómica y segura entre hilos."""
        self.root.mkdir(parents=True, exist_ok=True)
        p = self._path(namespace, key)
        raw = json.dumps({"ts": time.time(), "payload": payload}, ensure_ascii=False)
        tmp = p.with_name(f"{p.name}.{threading.get_ident()}.tmp")
        with self._lock:
            try:
                tmp.write_text(raw, encoding="utf-8")
                tmp.replace(p)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                p.write_text(raw, encoding="utf-8")


class _HTMLTableAndTextParser(HTMLParser):
    """Parser HTML sin dependencias que separa texto limpio y tablas estructuradas."""

    _IGNORE_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr", "section", "article"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._in_title = False
        self._in_h1 = False
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self.text_parts: list[str] = []
        self.tables: list[dict[str, Any]] = []
        self._table_stack: list[dict[str, Any]] = []
        self._current_cell: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._IGNORE_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth:
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "h1" and not self.h1_parts:
            self._in_h1 = True
        elif t == "table":
            self._table_stack.append({"cls": attr_map.get("class", ""), "rows": []})
        elif t == "tr" and self._table_stack:
            self._table_stack[-1]["rows"].append([])
        elif t in ("th", "td") and self._table_stack and self._table_stack[-1]["rows"]:
            self._current_cell = {"tag": t, "parts": []}

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._IGNORE_TAGS:
            self._ignore_depth = max(0, self._ignore_depth - 1)
            return
        if self._ignore_depth:
            return
        if t == "title":
            self._in_title = False
        elif t == "h1":
            self._in_h1 = False
        elif t in ("th", "td") and self._current_cell is not None and self._table_stack:
            cell_txt = re.sub(r"\s+", " ", "".join(self._current_cell["parts"])).strip()
            self._table_stack[-1]["rows"][-1].append((self._current_cell["tag"], cell_txt))
            self._current_cell = None
        elif t == "table" and self._table_stack:
            tbl = self._table_stack.pop()
            if tbl["rows"]:
                self.tables.append(tbl)
        if t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._in_h1:
            self.h1_parts.append(data)
        if self._current_cell is not None:
            self._current_cell["parts"].append(data)
        self.text_parts.append(data)


def _es_pagina_desambiguacion(titulo: str, texto: str, html: str = "") -> bool:
    low_html = (html or "")[:8000].lower()
    low_head = f"{titulo} {texto[:600]}".lower()
    low_head_norm = norm_texto(low_head)
    return any(m in low_html or m in low_head or norm_texto(m) in low_head_norm for m in _DISAMBIG_MARKERS)


def extraer_texto_y_tablas_html(html: str, url: str = "") -> DocumentoWeb:
    """Convierte HTML crudo en texto limpio, infobox clave-valor y lista de tablas DataFrame."""
    parser = _HTMLTableAndTextParser()
    parser.feed(html or "")
    parser.close()

    titulo = re.sub(r"\s+", " ", "".join(parser.h1_parts) or "".join(parser.title_parts)).strip()
    raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in "".join(parser.text_parts).splitlines()]
    texto = "\n".join(ln for ln in raw_lines if ln)
    if len(texto) > MAX_TEXTO_CHARS:
        texto = texto[:MAX_TEXTO_CHARS]

    infobox: dict[str, str] = {}
    tablas: list[pd.DataFrame] = []
    for tbl in parser.tables:
        rows = [r for r in tbl["rows"] if any(txt for _, txt in r)]
        if not rows:
            continue
        # Heurística de infobox: filas de 2 celdas con th+td o clase infobox
        pares_kv = [r for r in rows if len(r) == 2 and r[0][1] and r[1][1] and (r[0][0] == "th" or "infobox" in tbl["cls"].lower())]
        if len(pares_kv) >= 2 and len(pares_kv) >= len(rows) * 0.4:
            for (_, k), (_, v) in pares_kv:
                infobox.setdefault(k, v)
            continue

        # Tabla tabular normal: requiere al menos 2 filas no vacías y ≥ 2 columnas
        headers = [txt or f"col_{i}" for i, (_, txt) in enumerate(rows[0])]
        body = [[txt for _, txt in r] for r in rows[1:]]
        if len(headers) >= 2 and len(body) >= 2:
            norm_rows = []
            for r in body:
                if len(r) < len(headers):
                    r = r + [""] * (len(headers) - len(r))
                elif len(r) > len(headers):
                    r = r[: len(headers)]
                norm_rows.append(r)
            # Evitar nombres de columna duplicados
            cols_unicas: list[str] = []
            seen: dict[str, int] = {}
            for h in headers:
                cnt = seen.get(h, 0)
                seen[h] = cnt + 1
                cols_unicas.append(h if cnt == 0 else f"{h}_{cnt}")
            tablas.append(pd.DataFrame(norm_rows, columns=cols_unicas))

    tipo = "disambiguation" if _es_pagina_desambiguacion(titulo, texto, html) else "standard"
    return DocumentoWeb(url=url, titulo=titulo, texto=texto, infobox=infobox, tablas=tablas, tipo_pagina=tipo)


def _default_fetcher(url: str, timeout: float) -> tuple[int, str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "es,en;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            ctype = str(resp.headers.get("Content-Type") or "text/html")
            raw = resp.read(MAX_DOWNLOAD_BYTES + 1)
            if len(raw) > MAX_DOWNLOAD_BYTES:
                raise FuenteError(f"La respuesta excede el límite seguro de {MAX_DOWNLOAD_BYTES // 1024} KB.")
            encoding = "utf-8"
            m = re.search(r"charset=([\w-]+)", ctype, re.I)
            if m:
                encoding = m.group(1)
            return status, ctype, raw.decode(encoding, errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(4096).decode("utf-8", errors="replace")
        except Exception:
            pass
        detectar_bloqueo_antibot(exc.code, body)
        raise FuenteError(f"Error HTTP {exc.code} al consultar '{url}'.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FuenteError(f"No se pudo conectar con '{url}': {exc}") from exc


def _descargar_texto(
    url: str,
    *,
    namespace: str,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 15.0,
) -> tuple[str, str, bool]:
    """Devuelve ``(body_text, content_type, desde_cache)`` aplicando validación anti-SSRF y caché."""
    clean_url = validar_url_publica(url)
    if cache is not None:
        cached = cache.get(namespace, clean_url)
        if isinstance(cached, dict) and "body" in cached:
            return str(cached["body"]), str(cached.get("ctype") or "text/html"), True

    fn = fetcher or _default_fetcher
    status, ctype, body = fn(clean_url, timeout)
    detectar_bloqueo_antibot(status, body)
    if status >= 400:
        raise FuenteError(f"Error HTTP {status} en '{clean_url}'.")
    if cache is not None:
        cache.set(namespace, clean_url, {"body": body, "ctype": ctype})
    return body, ctype, False


def obtener_url_publica(
    url: str,
    *,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 15.0,
) -> DocumentoWeb:
    """Fetch + Parse de una URL pública HTML/JSON con anti-SSRF, anti-bot y caché."""
    clean_url = validar_url_publica(url)
    if cache is not None:
        cached = cache.get("doc", clean_url)
        if isinstance(cached, dict):
            return DocumentoWeb.from_cache_dict(cached)

    body, ctype, _ = _descargar_texto(clean_url, namespace="raw_url", cache=None, fetcher=fetcher, timeout=timeout)
    if "json" in ctype.lower():
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise FuenteError("La URL indicó JSON pero el cuerpo no es válido.") from exc
        if isinstance(data, list) and data and isinstance(data[0], dict):
            doc = DocumentoWeb(
                url=clean_url,
                titulo=clean_url,
                texto=json.dumps(data[:20], ensure_ascii=False)[:MAX_TEXTO_CHARS],
                tablas=[pd.DataFrame(data)],
                origen="url_publica",
            )
        else:
            doc = DocumentoWeb(
                url=clean_url,
                titulo=clean_url,
                texto=json.dumps(data, ensure_ascii=False)[:MAX_TEXTO_CHARS],
                origen="url_publica",
            )
    else:
        doc = extraer_texto_y_tablas_html(body, url=clean_url)
        doc.origen = "url_publica"

    if cache is not None:
        cache.set("doc", clean_url, doc.to_cache_dict())
    return doc


def _wikipedia_query(entidad: str, tipo_entidad: str) -> str:
    pistas = {
        "pelicula": "película",
        "pais": "país",
        "ciudad": "ciudad",
        "empresa": "empresa",
        "libro": "libro",
        "universidad": "universidad",
    }
    pista = pistas.get(tipo_entidad, "")
    return f"{entidad} {pista}".strip()


def buscar_candidatos_wikipedia(
    entidad: str,
    tipo_entidad: str = "",
    *,
    idioma: str = "es",
    limite: int = 3,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 15.0,
) -> list[DocumentoWeb]:
    """Busca hasta ``limite`` artículos candidatos en Wikipedia (sin asumir que el #1 es correcto)."""
    entidad_clean = (entidad or "").strip()
    if not entidad_clean:
        return []
    lang = re.sub(r"[^a-z-]", "", (idioma or "es").lower()) or "es"
    query = _wikipedia_query(entidad_clean, tipo_entidad)
    search_url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={urllib.parse.quote(query)}&format=json&utf8=1&srlimit={int(max(1, limite))}"
    )
    body, _, _ = _descargar_texto(search_url, namespace="wiki_search", cache=cache, fetcher=fetcher, timeout=timeout)
    try:
        search_data = json.loads(body)
    except ValueError:
        return []
    hits = ((search_data.get("query") or {}).get("search") or [])[:limite]
    # Si la búsqueda contextualizada devolvió vacío y tenía pista de tipo, reintentar solo con la entidad
    if not hits and query != entidad_clean:
        fallback_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(entidad_clean)}&format=json&utf8=1&srlimit={int(max(1, limite))}"
        )
        body2, _, _ = _descargar_texto(fallback_url, namespace="wiki_search", cache=cache, fetcher=fetcher, timeout=timeout)
        try:
            hits = (((json.loads(body2)).get("query") or {}).get("search") or [])[:limite]
        except ValueError:
            hits = []

    docs: list[DocumentoWeb] = []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
        page_url = f"https://{lang}.wikipedia.org/wiki/{slug}"
        if cache is not None:
            cached_doc = cache.get("doc", page_url)
            if isinstance(cached_doc, dict):
                docs.append(DocumentoWeb.from_cache_dict(cached_doc))
                continue

        doc: DocumentoWeb | None = None
        # Intentar parse HTML ligero de MediaWiki (trae infobox + texto completo)
        parse_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=parse&page={slug}"
            "&prop=text&redirects=1&format=json&utf8=1"
        )
        try:
            parse_body, _, _ = _descargar_texto(parse_url, namespace="wiki_parse", cache=None, fetcher=fetcher, timeout=timeout)
            parse_json = json.loads(parse_body)
            html_fragment = ((parse_json.get("parse") or {}).get("text") or {}).get("*") or ""
            if html_fragment:
                doc = extraer_texto_y_tablas_html(html_fragment, url=page_url)
                doc.titulo = str((parse_json.get("parse") or {}).get("title") or doc.titulo or title)
        except (FuenteError, ValueError):
            doc = None

        if doc is None or not doc.texto.strip():
            # Fallback al resumen REST o snippet de búsqueda
            summary_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{slug}"
            try:
                sum_body, _, _ = _descargar_texto(summary_url, namespace="wiki_summary", cache=None, fetcher=fetcher, timeout=timeout)
                sum_json = json.loads(sum_body)
                extract = str(sum_json.get("extract") or "").strip()
                tipo_pag = "disambiguation" if sum_json.get("type") == "disambiguation" else "standard"
                doc = DocumentoWeb(
                    url=page_url,
                    titulo=str(sum_json.get("title") or title),
                    texto=extract[:MAX_TEXTO_CHARS],
                    tipo_pagina=tipo_pag,
                    origen="wikipedia",
                )
            except (FuenteError, ValueError):
                snippet = re.sub(r"<[^>]+>", " ", str(hit.get("snippet") or ""))
                doc = DocumentoWeb(url=page_url, titulo=title, texto=snippet.strip(), origen="wikipedia")

        doc.origen = "wikipedia"
        if cache is not None:
            cache.set("doc", page_url, doc.to_cache_dict())
        docs.append(doc)
    return docs


def _limpiar_tabla_web(df: pd.DataFrame) -> pd.DataFrame:
    """Quita anotaciones tipo ``[1]`` o espacios extra de celdas y encabezados."""
    out = df.copy()
    out.columns = [re.sub(r"\[[^\]]+\]", "", str(c)).strip() or f"col_{i}" for i, c in enumerate(out.columns)]
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda v: re.sub(r"\[[^\]]+\]", "", v).strip() if isinstance(v, str) else v
            )
    return out


def buscar_tablas_web(
    consulta_o_url: str,
    *,
    modo: str = "wikipedia",
    idioma: str = "es",
    limite_paginas: int = 3,
    cache: CacheDisco | None = None,
    fetcher: FetcherFn | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Busca datasets tabulares en Wikipedia o descarga una tabla/CSV desde una URL pública."""
    texto_in = (consulta_o_url or "").strip()
    if not texto_in:
        raise ValueError("Escribe un tema para buscar o pega una URL pública.")

    cache_obj = cache if cache is not None else CacheDisco()
    usar_url = modo == "url" or texto_in.lower().startswith(("http://", "https://"))
    encontradas: list[dict[str, Any]] = []

    if usar_url:
        clean_url = validar_url_publica(texto_in)
        body, ctype, _ = _descargar_texto(
            clean_url, namespace="raw_dataset_url", cache=cache_obj, fetcher=fetcher, timeout=timeout
        )
        es_csv = (
            "csv" in ctype.lower()
            or "tab-separated" in ctype.lower()
            or clean_url.lower().split("?", 1)[0].endswith((".csv", ".tsv"))
            or ("<html" not in body[:400].lower() and "<table" not in body[:800].lower())
        )
        if es_csv:
            try:
                sep = "\t" if clean_url.lower().split("?", 1)[0].endswith(".tsv") or "tab-separated" in ctype.lower() else None
                df_csv = pd.read_csv(io.StringIO(body), sep=sep, engine="python" if sep is None else "c")
            except Exception as exc:
                raise FuenteError(f"No se pudo interpretar la respuesta como CSV/tabla: {exc}") from exc
            if len(df_csv) < 3 or df_csv.shape[1] < 2:
                raise FuenteError("La tabla descargada tiene muy pocas filas o columnas útiles.")
            df_clean = _limpiar_tabla_web(df_csv)
            nombre = Path(urllib.parse.urlparse(clean_url).path).stem or "dataset_web"
            encontradas.append(
                {
                    "id": "url_0",
                    "etiqueta": f"{nombre} — CSV público ({len(df_clean)} filas × {df_clean.shape[1]} cols)",
                    "titulo": nombre,
                    "url": clean_url,
                    "filas": int(len(df_clean)),
                    "columnas": int(df_clean.shape[1]),
                    "df": df_clean,
                }
            )
            return encontradas

        doc = extraer_texto_y_tablas_html(body, url=clean_url)
        docs = [doc]
    else:
        docs = buscar_candidatos_wikipedia(
            texto_in,
            "",
            idioma=idioma,
            limite=limite_paginas,
            cache=cache_obj,
            fetcher=fetcher,
            timeout=timeout,
        )

    idx = 0
    for doc in docs:
        if doc.tipo_pagina == "disambiguation":
            continue
        for t_idx, tbl in enumerate(doc.tablas):
            if len(tbl) < 3 or tbl.shape[1] < 2:
                continue
            df_clean = _limpiar_tabla_web(tbl)
            cols_preview = ", ".join(str(c) for c in list(df_clean.columns)[:4])
            etiqueta = (
                f"{doc.titulo or 'Tabla'} (#{t_idx + 1}: {len(df_clean)}×{df_clean.shape[1]} · {cols_preview})"
            )
            encontradas.append(
                {
                    "id": f"tbl_{idx}",
                    "etiqueta": etiqueta,
                    "titulo": doc.titulo or f"tabla_{idx}",
                    "url": doc.url,
                    "filas": int(len(df_clean)),
                    "columnas": int(df_clean.shape[1]),
                    "df": df_clean,
                }
            )
            idx += 1
    return encontradas
