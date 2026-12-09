"""Leer tablas de texto con una receta: Qwen (o la heurística) decide cómo leer y el código lee.

Sirve para archivos que no son un CSV limpio: ``.txt``/``.dat``/``.data`` con columnas separadas por
espacios o de ancho fijo, tablas Markdown, archivos con líneas de título antes de la tabla, tablas
sin encabezado cuya documentación enumera las columnas (el ``.names`` de los datasets de UCI) o un
ZIP que trae los datos y su descripción. También lee los CSV nativos (detecta ``,`` ``;`` tab ``|``).

Qwen **nunca escribe filas**: solo elige entre opciones cerradas (formato, separador, si la primera
fila es encabezado, cuántas líneas saltar) y, si no hay encabezado, propone nombres de columna
sacados de la documentación. El código valida la receta, lee con polars y el usuario confirma la
lectura antes de que se use.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

# Extensiones que se leen como texto. Cualquier otra extensión desconocida también, si su
# contenido es texto (ver ``es_texto``).
TEXT_SUFFIXES = {".txt", ".dat", ".data", ".prn", ".asc", ".text", ".md", ".out", ".tab"}
FORMATOS = ("delimitado", "espacios", "ancho_fijo", "markdown")
SEPARADORES = {",": ",", ";": ";", "tab": "\t", "|": "|"}
MAX_SALTAR = 30
MAX_BYTES_MUESTRA = 65536
MAX_LINEAS_MUESTRA = 40
MAX_NESTED_ZIP_BYTES = 25 * 1024 * 1024

# Archivos de un ZIP que describen los datos en vez de contenerlos.
_DESCRIPCION_SUFIJOS = {".names", ".md", ".rst"}
_DESCRIPCION_NOMBRES = re.compile(r"^(readme|leeme|description|descripcion|info|notes|notas|names)$", re.I)
_DATOS_SUFIJOS = {".csv", ".data", ".dat", ".txt", ".tsv", ".prn", ".tab", ""}
_DATOS_ESTRUCTURADOS = {".csv", ".data", ".dat", ".tsv", ".prn", ".tab"}
_PROSA_ATRIBUTOS = re.compile(r"^\s*(#\s*attributes?\b|1[\.\)\s]+[A-Za-z_][\w\-]*\s*[-:])", re.I | re.M)
_RUIDO_ZIP = re.compile(r"(^|/)(__MACOSX|\.)|(^|/)index$", re.I)
_MARKDOWN_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_ENUMERADO = re.compile(r"^\s*(\d{1,3})\.\s+([A-Za-z_][\w\- ]*?)\s*(?::|\t|\s{2,}|$)")


@dataclass
class Receta:
    """Cómo leer un texto como tabla. Todos los campos son opciones cerradas o se validan."""

    formato: str = "delimitado"
    separador: str = ","
    encabezado: bool = True
    saltar: int = 0
    nombres: list[str] = field(default_factory=list)
    origen: str = "reglas"

    def to_dict(self) -> dict[str, Any]:
        """Serializa la receta de lectura de texto a diccionario."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Receta":
        """Normaliza y valida; lanza ``ValueError`` si algo no está entre las opciones."""
        formato = str(raw.get("formato") or "delimitado")
        if formato not in FORMATOS:
            raise ValueError(f"formato desconocido: {formato}")
        separador = str(raw.get("separador") or ",")
        if formato == "delimitado" and separador not in SEPARADORES:
            raise ValueError(f"separador desconocido: {separador}")
        saltar = int(raw.get("saltar") or 0)
        if not 0 <= saltar <= MAX_SALTAR:
            raise ValueError(f"líneas a saltar fuera de rango: {saltar}")
        nombres = [re.sub(r"\s+", "_", str(n).strip()) for n in (raw.get("nombres") or []) if str(n).strip()]
        return cls(formato=formato, separador=separador if formato == "delimitado" else formato,
                   encabezado=bool(raw.get("encabezado", True)), saltar=saltar, nombres=nombres,
                   origen=str(raw.get("origen") or "reglas"))

    def es_trivial(self) -> bool:
        """Un CSV de toda la vida: no hace falta que el usuario confirme cómo se leyó."""
        return self.formato == "delimitado" and self.encabezado and self.saltar == 0 and not self.nombres


# ---------------------------------------------------------------------------
# Texto
# ---------------------------------------------------------------------------


def decodificar(raw: bytes) -> str | None:
    """Texto si los bytes parecen texto (UTF-8 o Latin-1, sin bytes de control); si no, ``None``."""
    if not raw or b"\x00" in raw[:8192]:
        return None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    muestra = text[:8192]
    control = sum(1 for ch in muestra if ord(ch) < 32 and ch not in "\r\n\t\f")
    return text if control / len(muestra) < 0.01 else None


def leer_texto(path: Path) -> str | None:
    """Lee un archivo completo como texto decodificado, o devuelve ``None`` si parece binario."""
    return decodificar(Path(path).read_bytes())


def es_texto(path: Path) -> bool:
    """Indica si el inicio de ``path`` corresponde a texto legible y no binario."""
    path = Path(path)
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return decodificar(fh.read(MAX_BYTES_MUESTRA)) is not None


def muestra_numerada(texto: str, n: int = MAX_LINEAS_MUESTRA) -> str:
    """Primeras líneas con su número (desde 0), para que el LLM cuente cuántas saltar."""
    return "\n".join(f"{i}: {line[:200]}" for i, line in enumerate(texto.splitlines()[:n]))


# ---------------------------------------------------------------------------
# ZIP con una tabla (y quizá su documentación)
# ---------------------------------------------------------------------------


def _entradas_zip(path: Path) -> list[tuple[str, int]]:
    """Lista ``(clave_miembro, tamano)`` ignorando ruido y abriendo hasta 1 nivel de ``.zip`` anidado."""
    out: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.is_dir() or _RUIDO_ZIP.search(info.filename):
                    continue
                if Path(info.filename).suffix.lower() == ".zip" and 0 < info.file_size <= MAX_NESTED_ZIP_BYTES:
                    try:
                        with zipfile.ZipFile(io.BytesIO(zf.read(info.filename))) as inner_zf:
                            for sub in inner_zf.infolist():
                                if sub.is_dir() or _RUIDO_ZIP.search(sub.filename):
                                    continue
                                out.append((f"{info.filename}::{sub.filename}", sub.file_size))
                        continue
                    except zipfile.BadZipFile:
                        pass
                out.append((info.filename, info.file_size))
    except zipfile.BadZipFile:
        return []
    return out


def _nombre_interno(clave: str) -> str:
    return clave.split("::", 1)[-1]


def tablas_en_zip(path: Path) -> list[tuple[str, str | None]]:
    """Lista ``(miembro_datos, miembro_descripcion)`` de tablas legibles en un ZIP o ZIP anidado."""
    entradas = _entradas_zip(Path(path))
    if not entradas:
        return []
    descripciones: list[tuple[str, int]] = [
        (k, sz) for k, sz in entradas if _es_descripcion(_nombre_interno(k))
    ]
    desc_keys = {k for k, _ in descripciones}
    candidatos = [
        (k, sz)
        for k, sz in entradas
        if k not in desc_keys and Path(_nombre_interno(k)).suffix.lower() in _DATOS_SUFIJOS
    ]
    if not candidatos:
        return []
    candidatos.sort(key=lambda item: -item[1])
    hay_estructurados = any(Path(_nombre_interno(k)).suffix.lower() in _DATOS_ESTRUCTURADOS for k, _ in candidatos)

    validos: list[tuple[str, int]] = []
    for k, sz in candidatos:
        texto = leer_miembro(path, k)
        if texto is None:
            continue
        suf = Path(_nombre_interno(k)).suffix.lower()
        if hay_estructurados and suf == ".txt" and _PROSA_ATRIBUTOS.search(texto[:4000]):
            descripciones.append((k, sz))
            continue
        muestra = "\n".join(texto.splitlines()[:120])
        try:
            leer(muestra, receta_heuristica(muestra), limite=25)
            validos.append((k, sz))
        except ValueError:
            if suf == ".txt":
                descripciones.append((k, sz))

    if not validos:
        return []

    resultado: list[tuple[str, str | None]] = []
    for k, _ in validos:
        stem = Path(_nombre_interno(k)).stem.lower()
        prefix = stem.split("-", 1)[0]
        ordenadas = sorted(
            descripciones,
            key=lambda d: (
                Path(_nombre_interno(d[0])).stem.lower() not in {stem, prefix},
                -d[1],
            ),
        )
        resultado.append((k, ordenadas[0][0] if ordenadas else None))
    return resultado


def tabla_en_zip(path: Path, miembro: str | None = None) -> tuple[str, str | None] | None:
    """``(miembro_datos, miembro_descripcion)`` principal (o el ``miembro`` elegido) si el ZIP trae tablas."""
    tablas = tablas_en_zip(path)
    if not tablas:
        return None
    if miembro:
        for m, desc in tablas:
            if m == miembro:
                return m, desc
    return tablas[0]


def leer_miembro(path: Path, miembro: str) -> str | None:
    """Lee y decodifica un archivo de texto contenido dentro de un ``.zip`` (o ``outer.zip::inner``)."""
    try:
        with zipfile.ZipFile(path) as zf:
            if "::" in miembro:
                outer, inner = miembro.split("::", 1)
                info = zf.getinfo(outer)
                if info.file_size > MAX_NESTED_ZIP_BYTES:
                    return None
                with zipfile.ZipFile(io.BytesIO(zf.read(outer))) as inner_zf:
                    return decodificar(inner_zf.read(inner))
            return decodificar(zf.read(miembro))
    except (KeyError, zipfile.BadZipFile, OSError):
        return None


def _es_descripcion(nombre: str) -> bool:
    p = Path(nombre)
    return p.suffix.lower() in _DESCRIPCION_SUFIJOS or bool(_DESCRIPCION_NOMBRES.match(p.stem))


# ---------------------------------------------------------------------------
# Recetas por reglas (también la red de seguridad cuando Qwen se equivoca)
# ---------------------------------------------------------------------------


def receta_csv_nativa(texto: str) -> Receta:
    """La misma detección que ``data_manager.read_csv`` (separador con ``csv.Sniffer`` y
    encabezado), para que lo que revisa el intake sea lo que después carga la app."""
    from data_manager import _looks_like_header_row

    muestra = texto[:MAX_BYTES_MUESTRA]
    try:
        sep = csv.Sniffer().sniff(muestra, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        encabezado = csv.Sniffer().has_header(muestra)
    except csv.Error:
        encabezado = True
    if not encabezado:
        primera = next((ln for ln in texto.splitlines() if ln.strip()), "")
        encabezado = _looks_like_header_row(next(csv.reader([primera], delimiter=sep)))
    clave = next(k for k, v in SEPARADORES.items() if v == sep)
    return Receta(formato="delimitado", separador=clave, encabezado=encabezado)


def receta_heuristica(texto: str, descripcion: str | None = None) -> Receta:
    """Infiere separador, salto inicial y nombres de columna sin necesidad de LLM."""
    lineas = texto.splitlines()[:200]
    if sum(1 for ln in lineas[:MAX_LINEAS_MUESTRA] if ln.strip().startswith("|")) >= 2:
        saltar = next((i for i, ln in enumerate(lineas) if ln.strip().startswith("|")), 0)
        return _con_nombres(Receta(formato="markdown", separador="markdown", saltar=saltar), texto, descripcion)

    mejor: tuple[int, int, str, int] | None = None  # (líneas consistentes, columnas, separador, saltar)
    for clave, sep in SEPARADORES.items():
        conteos = [len(next(csv.reader([ln], delimiter=sep))) if ln.strip() else 0 for ln in lineas]
        candidato = _bloque_consistente(conteos)
        if candidato and (mejor is None or candidato[:2] > mejor[:2]):
            mejor = (*candidato[:2], clave, candidato[2])
    espacios = _bloque_consistente([len(ln.split()) if ln.strip() else 0 for ln in lineas])
    if espacios and (mejor is None or espacios[0] > mejor[0] + 2):
        receta = Receta(formato="espacios", separador="espacios", saltar=espacios[2])
    elif mejor:
        receta = Receta(formato="delimitado", separador=mejor[2], saltar=mejor[3])
    else:
        receta = Receta()
    return _con_nombres(receta, texto, descripcion)


def _bloque_consistente(conteos: list[int]) -> tuple[int, int, int] | None:
    """El bloque más largo de líneas con el mismo número (≥2) de campos: ``(largo, campos, inicio)``."""
    mejor = None
    i = 0
    while i < len(conteos):
        if conteos[i] < 2:
            i += 1
            continue
        j = i
        while j + 1 < len(conteos) and conteos[j + 1] in (conteos[i], 0):
            j += 1
        largo = sum(1 for c in conteos[i : j + 1] if c)
        if largo >= 2 and (mejor is None or largo > mejor[0]):
            mejor = (largo, conteos[i], i)
        i = j + 1
    return mejor


def _con_nombres(receta: Receta, texto: str, descripcion: str | None) -> Receta:
    """Decide si la primera fila es encabezado; si no lo es, busca nombres en la documentación."""
    from data_manager import _looks_like_header_row  # misma regla que usa la carga final

    try:
        filas = _filas(texto, Receta(**{**receta.to_dict(), "encabezado": False, "nombres": []}), limite=5)
    except ValueError:
        return receta
    if not filas:
        return receta
    receta.encabezado = _looks_like_header_row(filas[0])
    if not receta.encabezado and descripcion:
        receta.nombres = nombres_de_descripcion(descripcion, len(filas[0]))
    return receta


def nombres_de_descripcion(descripcion: str, n_columnas: int) -> list[str]:
    """Lista numerada ``1. nombre`` … ``n. nombre`` con exactamente ``n_columnas`` elementos."""
    corridas: list[list[str]] = []
    for linea in descripcion.splitlines():
        m = _ENUMERADO.match(linea)
        if not m:
            continue
        numero, nombre = int(m.group(1)), re.sub(r"\s+", "_", m.group(2).strip())
        if numero == 1:
            corridas.append([nombre])
        elif corridas and numero == len(corridas[-1]) + 1:
            corridas[-1].append(nombre)
    for corrida in corridas:
        if len(corrida) == n_columnas and len(set(corrida)) == n_columnas:
            return corrida
    return []


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------


def leer(texto: str, receta: Receta, *, limite: int | None = None) -> pl.DataFrame:
    """Aplica la receta. ``ValueError`` si no sale una tabla de al menos 2 columnas y 1 fila."""
    filas = _filas(texto, receta, limite=None if limite is None else limite + 1)
    if not filas:
        raise ValueError("El archivo no tiene filas de datos.")
    ancho = len(filas[0])
    if receta.encabezado:
        nombres, filas = _unicos(filas[0]), filas[1:]
    else:
        nombres = receta.nombres if len(receta.nombres) == ancho else [f"col_{i}" for i in range(ancho)]
    if limite is not None:
        filas = filas[:limite]
    df = pl.DataFrame(filas, schema=[(n, pl.String) for n in nombres], orient="row")
    df = _tipar(_limpiar(df))
    df = df.filter(~pl.all_horizontal(pl.all().is_null()))
    if df.height == 0 or df.width < 2:
        raise ValueError("Solo encontré una columna: la tabla necesita al menos 2 (datos + lo que quieres predecir).")
    return df


def _filas(texto: str, receta: Receta, *, limite: int | None = None) -> list[list[str]]:
    """Las filas como listas de texto, todas del mismo ancho (si no, ``ValueError``)."""
    lineas = texto.splitlines()[receta.saltar :]
    if receta.formato == "delimitado":
        cuerpo = "\n".join(lineas).encode("utf-8")
        try:
            df = pl.read_csv(io.BytesIO(cuerpo), separator=SEPARADORES[receta.separador], has_header=False,
                             infer_schema=False, n_rows=limite, empty_string_is_null=False)
        except (pl.exceptions.PolarsError, ValueError) as exc:
            raise ValueError(f"No pude leer la tabla así: {str(exc).splitlines()[0][:160]}") from exc
        filas = [list(r) for r in df.rows()]
    elif receta.formato == "espacios":
        filas = [ln.split() for ln in lineas if ln.strip()]
    elif receta.formato == "markdown":
        filas = [[c.strip() for c in ln.strip().strip("|").split("|")]
                 for ln in lineas if ln.strip().startswith("|") and not _MARKDOWN_SEP.match(ln)]
    else:  # ancho_fijo
        filas = _ancho_fijo([ln for ln in lineas if ln.strip()])
    filas = [[("" if c is None else str(c)) for c in f] for f in filas[: limite or None] if any(f)]
    anchos = {len(f) for f in filas}
    if len(anchos) > 1:
        raise ValueError(f"Las filas no tienen el mismo número de columnas ({sorted(anchos)[:5]}).")
    return filas


def _ancho_fijo(lineas: list[str]) -> list[list[str]]:
    """Columnas de ancho fijo: los cortes son las posiciones en blanco en todas las líneas."""
    if not lineas:
        return []
    ancho = max(len(ln) for ln in lineas)
    vacia = [all(i >= len(ln) or ln[i] == " " for ln in lineas) for i in range(ancho)]
    cortes, inicio = [], None
    for i, blanco in enumerate([*vacia, True]):
        if not blanco and inicio is None:
            inicio = i
        elif blanco and inicio is not None:
            cortes.append((inicio, i))
            inicio = None
    return [[ln[a:b].strip() for a, b in cortes] for ln in lineas]


def _unicos(nombres: list[str]) -> list[str]:
    vistos: dict[str, int] = {}
    out = []
    for i, n in enumerate(nombres):
        n = str(n).strip() or f"col_{i}"
        if n in vistos:
            vistos[n] += 1
            n = f"{n}_{vistos[n]}"
        else:
            vistos[n] = 0
        out.append(n)
    return out


def _limpiar(df: pl.DataFrame) -> pl.DataFrame:
    """Quita espacios y convierte los marcadores de vacío (``NA``, ``?``, ``-``…) en nulos."""
    from data_manager import NA_TOKENS

    return df.with_columns(
        pl.when(pl.col(c).str.strip_chars().is_in(NA_TOKENS)).then(None)
        .otherwise(pl.col(c).str.strip_chars()).alias(c)
        for c in df.columns
    )


def _tipar(df: pl.DataFrame) -> pl.DataFrame:
    """Columnas de texto que son todas enteros o decimales pasan a número (sin perder valores)."""
    out = []
    for c in df.columns:
        s = df[c]
        for tipo in (pl.Int64, pl.Float64):
            convertida = s.cast(tipo, strict=False)
            if convertida.null_count() == s.null_count():
                s = convertida
                break
        out.append(s)
    return pl.DataFrame(out)


def describir(receta: Receta, df: pl.DataFrame, n_filas: int | None = None) -> str:
    """Texto corto para la confirmación: cómo se leyó y qué columnas salieron."""
    como = {
        "delimitado": f"separada por «{receta.separador}»",
        "espacios": "separada por espacios",
        "ancho_fijo": "de columnas de ancho fijo",
        "markdown": "en formato Markdown",
    }[receta.formato]
    partes = [f"Leer como tabla {como}"]
    if receta.saltar:
        partes.append(f"saltando {receta.saltar} línea(s) iniciales")
    if not receta.encabezado:
        partes.append("con nombres de columna tomados de la documentación" if receta.nombres
                      else "sin encabezado (columnas col_0, col_1…)")
    cols = df.columns
    resumen = ", ".join(cols[:8]) + (f"… (+{len(cols) - 8})" if len(cols) > 8 else "")
    filas = f"{n_filas} filas, " if n_filas is not None else ""
    return f"{', '.join(partes)}: {filas}{len(cols)} columnas ({resumen})."
