"""Diagnóstico local de suficiencia y propuesta estrictamente relevante de enriquecimiento.

Distingue dos escenarios sin realizar peticiones de red:
1. ``mejorar_train``: faltan variables predictivas útiles (o hay una columna de entidad cuyo nombre
   por sí solo no aporta señal numérica/categórica densa al modelo).
2. ``responder_pregunta``: el dataset puede bastar en volumen, pero no contiene el atributo
   específico necesario para responder la pregunta de negocio del usuario.

Si el dataset ya es suficiente (p. ej. Iris o Wine Quality sin pregunta externa) o las columnas
existentes ya cubren la pregunta, devuelve ``modo="suficiente"`` y ``propuestas=[]`` para evitar
introducir ruido o fuga de datos.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import pandas as pd

import data_manager as dm
from asistente.perfil import perfil_dataset
from intake.llm_client import _chat, ollama_healthy, resolve_provider

MIN_RELEVANCIA = 0.65
ModoEnriquecimiento = Literal["suficiente", "mejorar_train", "responder_pregunta"]
RiesgoTemporal = Literal["bajo", "medio", "alto"]
TipoDato = Literal["numerica", "categorica"]
FuenteSugerida = Literal["wikipedia", "url_publica"]

_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "ante", "bajo", "cada", "como", "con", "cual", "cuales", "cuando", "cuanto",
        "cuanta", "cuantos", "cuantas", "de", "del", "desde", "donde", "dos", "el", "ella", "ellas",
        "ellos", "en", "entre", "era", "es", "esa", "ese", "eso", "esta", "este", "esto", "fue", "ha",
        "hace", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis", "mucho",
        "muy", "no", "nos", "o", "otra", "otro", "para", "pero", "por", "porque", "que", "quien",
        "saber", "se", "ser", "si", "sin", "sobre", "son", "su", "sus", "tal", "tambien", "tan",
        "tener", "tiene", "tienen", "tu", "un", "una", "uno", "unos", "y", "ya",
        "about", "and", "are", "for", "from", "how", "in", "is", "of", "on", "or", "the", "to", "what",
        "which", "who", "with",
    }
)

_ENTIDAD_PISTAS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pelicula", ("pelicula", "peliculas", "film", "movie", "titulo", "title", "cine", "estreno_titulo")),
    ("pais", ("pais", "paises", "country", "countries", "nation", "nacion", "estado")),
    ("ciudad", ("ciudad", "ciudades", "city", "cities", "municipio", "localidad", "capital")),
    ("empresa", ("empresa", "empresas", "compania", "company", "companies", "marca", "brand", "corporacion")),
    ("libro", ("libro", "libros", "book", "books", "novela", "novel", "obra")),
    ("universidad", ("universidad", "universidades", "university", "universities", "campus", "facultad")),
)

# Catálogo determinista de atributos externos bien definidos y causales.
# Cada entrada exige relevancia clara y precisa si tiene riesgo de fuga temporal.
_CATALOGO_ATRIBUTOS: dict[str, dict[str, Any]] = {
    "poblacion": {
        "nombre_columna": "ext_poblacion",
        "descripcion": "Población total de la entidad (habitantes)",
        "tipo_dato": "numerica",
        "unidad": "habitantes",
        "keywords": ["poblacion", "habitantes", "population", "censo"],
        "riesgo_fuga_temporal": "medio",
        "motivo_fuga": "La población actual en la web puede ser posterior a la fecha de tus registros.",
        "tipos_entidad": {"pais", "ciudad", "general"},
        "score": 0.88,
    },
    "pib": {
        "nombre_columna": "ext_pib_usd",
        "descripcion": "Producto Interno Bruto nominal o estimado",
        "tipo_dato": "numerica",
        "unidad": "USD",
        "keywords": ["pib", "gdp", "producto interno bruto", "economia"],
        "riesgo_fuga_temporal": "alto",
        "motivo_fuga": "El PIB publicado suele reflejar el último año disponible y puede filtrar el futuro en series históricas.",
        "tipos_entidad": {"pais", "ciudad"},
        "score": 0.85,
    },
    "superficie": {
        "nombre_columna": "ext_superficie_km2",
        "descripcion": "Superficie geográfica en km²",
        "tipo_dato": "numerica",
        "unidad": "km2",
        "keywords": ["superficie", "area", "extension", "km2", "territorio"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pais", "ciudad"},
        "score": 0.82,
    },
    "capital": {
        "nombre_columna": "ext_capital",
        "descripcion": "Ciudad capital del país o territorio",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["capital"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pais"},
        "score": 0.86,
    },
    "idioma": {
        "nombre_columna": "ext_idioma_oficial",
        "descripcion": "Idioma principal u oficial",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["idioma", "lengua", "language", "oficial"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pais", "ciudad", "pelicula", "libro"},
        "score": 0.78,
    },
    "anio_estreno": {
        "nombre_columna": "ext_anio_estreno",
        "descripcion": "Año de estreno o lanzamiento original",
        "tipo_dato": "numerica",
        "unidad": "año",
        "keywords": ["estreno", "lanzamiento", "release", "anio", "fecha de estreno"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pelicula", "libro"},
        "score": 0.84,
    },
    "duracion": {
        "nombre_columna": "ext_duracion_min",
        "descripcion": "Duración de la película en minutos",
        "tipo_dato": "numerica",
        "unidad": "min",
        "keywords": ["duracion", "minutos", "runtime", "metraje"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pelicula"},
        "score": 0.83,
    },
    "presupuesto": {
        "nombre_columna": "ext_presupuesto_usd",
        "descripcion": "Presupuesto de producción declarado",
        "tipo_dato": "numerica",
        "unidad": "USD",
        "keywords": ["presupuesto", "budget", "costo"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pelicula"},
        "score": 0.87,
    },
    "genero": {
        "nombre_columna": "ext_genero",
        "descripcion": "Género principal de la obra",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["genero", "genre", "categoria"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pelicula", "libro"},
        "score": 0.84,
    },
    "director": {
        "nombre_columna": "ext_director",
        "descripcion": "Director o realizador principal",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["director", "dirigida por", "realizador"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"pelicula"},
        "score": 0.76,
    },
    "recaudacion": {
        "nombre_columna": "ext_recaudacion_usd",
        "descripcion": "Recaudación o taquilla total reportada",
        "tipo_dato": "numerica",
        "unidad": "USD",
        "keywords": ["recaudacion", "taquilla", "box office", "ventas"],
        "riesgo_fuga_temporal": "alto",
        "motivo_fuga": "La recaudación total ocurre después del estreno; úsala solo si tu objetivo es posterior o explicativo.",
        "tipos_entidad": {"pelicula"},
        "score": 0.80,
    },
    "vistas_trailer": {
        "nombre_columna": "ext_vistas_trailer",
        "descripcion": "Vistas acumuladas del tráiler oficial antes o alrededor del estreno",
        "tipo_dato": "numerica",
        "unidad": "vistas",
        "keywords": ["vistas", "trailer", "reproducciones", "views", "expectacion"],
        "riesgo_fuga_temporal": "alto",
        "motivo_fuga": "Las vistas visibles hoy en la web acumulan tráfico posterior al estreno; verifica la fecha de corte.",
        "tipos_entidad": {"pelicula"},
        "score": 0.82,
    },
    "anio_fundacion": {
        "nombre_columna": "ext_anio_fundacion",
        "descripcion": "Año de fundación de la organización",
        "tipo_dato": "numerica",
        "unidad": "año",
        "keywords": ["fundacion", "fundada", "founded", "creacion", "antiguedad"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"empresa", "universidad"},
        "score": 0.81,
    },
    "empleados": {
        "nombre_columna": "ext_empleados",
        "descripcion": "Número reportado de empleados o plantilla",
        "tipo_dato": "numerica",
        "unidad": "personas",
        "keywords": ["empleados", "plantilla", "employees", "trabajadores"],
        "riesgo_fuga_temporal": "alto",
        "motivo_fuga": "La plantilla actual puede diferir del periodo original de tus filas.",
        "tipos_entidad": {"empresa", "universidad"},
        "score": 0.84,
    },
    "ingresos": {
        "nombre_columna": "ext_ingresos_usd",
        "descripcion": "Ingresos anuales reportados",
        "tipo_dato": "numerica",
        "unidad": "USD",
        "keywords": ["ingresos", "facturacion", "revenue"],
        "riesgo_fuga_temporal": "alto",
        "motivo_fuga": "Los ingresos públicos suelen corresponder al último cierre fiscal disponible.",
        "tipos_entidad": {"empresa"},
        "score": 0.83,
    },
    "sector": {
        "nombre_columna": "ext_sector",
        "descripcion": "Sector o industria principal",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["sector", "industria", "rubro", "industry"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"empresa"},
        "score": 0.82,
    },
    "sede": {
        "nombre_columna": "ext_sede",
        "descripcion": "Ciudad o país sede",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["sede", "headquarters", "ubicacion"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"empresa", "universidad"},
        "score": 0.78,
    },
    "autor": {
        "nombre_columna": "ext_autor",
        "descripcion": "Autor principal de la obra",
        "tipo_dato": "categorica",
        "unidad": "",
        "keywords": ["autor", "escritor", "author"],
        "riesgo_fuga_temporal": "bajo",
        "motivo_fuga": "",
        "tipos_entidad": {"libro"},
        "score": 0.80,
    },
    "estudiantes": {
        "nombre_columna": "ext_estudiantes",
        "descripcion": "Matrícula total de estudiantes",
        "tipo_dato": "numerica",
        "unidad": "estudiantes",
        "keywords": ["estudiantes", "matricula", "alumnos", "students"],
        "riesgo_fuga_temporal": "medio",
        "motivo_fuga": "La matrícula puede variar según el ciclo reportado.",
        "tipos_entidad": {"universidad"},
        "score": 0.82,
    },
}

_ENTIDAD_DEFAULT_ATRIBUTOS: dict[str, list[str]] = {
    "pelicula": ["presupuesto", "duracion", "genero", "anio_estreno"],
    "pais": ["poblacion", "pib", "superficie"],
    "ciudad": ["poblacion", "superficie"],
    "empresa": ["sector", "anio_fundacion", "empleados"],
    "libro": ["genero", "anio_estreno", "autor"],
    "universidad": ["anio_fundacion", "estudiantes", "sede"],
    "general": ["poblacion"],
}


def norm_texto(valor: Any) -> str:
    """Normaliza texto en minúsculas sin acentos ni signos raros para comparar conceptos."""
    txt = unicodedata.normalize("NFKD", str(valor or ""))
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = re.sub(r"[^a-zA-Z0-9]+", " ", txt).strip().lower()
    return txt


def tokens_significativos(valor: Any) -> list[str]:
    """Devuelve tokens normalizados quitando stopwords simples."""
    return [t for t in norm_texto(valor).split() if len(t) >= 2 and t not in _STOPWORDS]


def slug_columna(nombre: str) -> str:
    """Convierte un nombre libre a ``ext_<snake_case>`` válido y sin colisiones."""
    base = norm_texto(nombre).replace(" ", "_")
    base = re.sub(r"_+", "_", base).strip("_") or "variable"
    if not base.startswith("ext_"):
        base = f"ext_{base}"
    return base


@dataclass
class PropuestaVariable:
    """Propuesta de variable externa para enriquecer el dataset por llave."""

    nombre_columna: str
    descripcion: str
    columna_llave: str | None
    tipo_entidad: str
    tipo_dato: TipoDato
    unidad: str = ""
    justificacion_relevancia: str = ""
    score_relevancia: float = 0.0
    riesgo_fuga_temporal: RiesgoTemporal = "bajo"
    motivo_fuga_temporal: str = ""
    fuente_sugerida: FuenteSugerida = "wikipedia"
    palabras_clave_busqueda: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa la propuesta a diccionario."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PropuestaVariable":
        """Valida y construye una ``PropuestaVariable`` desde JSON."""
        tipo_dato = data.get("tipo_dato")
        if tipo_dato not in ("numerica", "categorica"):
            tipo_dato = "numerica"
        riesgo = data.get("riesgo_fuga_temporal")
        if riesgo not in ("bajo", "medio", "alto"):
            riesgo = "bajo"
        fuente = data.get("fuente_sugerida")
        if fuente not in ("wikipedia", "url_publica"):
            fuente = "wikipedia"
        return cls(
            nombre_columna=slug_columna(str(data.get("nombre_columna") or "variable")),
            descripcion=str(data.get("descripcion") or "").strip(),
            columna_llave=(str(data["columna_llave"]) if data.get("columna_llave") else None),
            tipo_entidad=str(data.get("tipo_entidad") or "general").strip().lower() or "general",
            tipo_dato=tipo_dato,
            unidad=str(data.get("unidad") or "").strip(),
            justificacion_relevancia=str(data.get("justificacion_relevancia") or "").strip(),
            score_relevancia=float(data.get("score_relevancia") or 0.0),
            riesgo_fuga_temporal=riesgo,
            motivo_fuga_temporal=str(data.get("motivo_fuga_temporal") or "").strip(),
            fuente_sugerida=fuente,
            palabras_clave_busqueda=[str(x).strip() for x in (data.get("palabras_clave_busqueda") or []) if str(x).strip()],
        )


@dataclass
class PlanEnriquecimiento:
    """Plan completo de diagnóstico y variables propuestas para enriquecer un CSV."""

    modo: ModoEnriquecimiento
    necesita_enriquecimiento: bool
    resumen: str
    columna_llave_sugerida: str | None = None
    tipo_entidad_sugerido: str = "general"
    propuestas: list[PropuestaVariable] = field(default_factory=list)
    rechazadas: list[dict[str, str]] = field(default_factory=list)
    avisos_fuga_temporal: list[str] = field(default_factory=list)
    llm: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el plan completo a diccionario."""
        return {
            "modo": self.modo,
            "necesita_enriquecimiento": self.necesita_enriquecimiento,
            "resumen": self.resumen,
            "columna_llave_sugerida": self.columna_llave_sugerida,
            "tipo_entidad_sugerido": self.tipo_entidad_sugerido,
            "propuestas": [p.to_dict() for p in self.propuestas],
            "rechazadas": list(self.rechazadas),
            "avisos_fuga_temporal": list(self.avisos_fuga_temporal),
            "llm": dict(self.llm),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanEnriquecimiento":
        """Reconstruye un ``PlanEnriquecimiento`` desde JSON."""
        modo = data.get("modo") if data.get("modo") in ("suficiente", "mejorar_train", "responder_pregunta") else "suficiente"
        return cls(
            modo=modo,
            necesita_enriquecimiento=bool(data.get("necesita_enriquecimiento")),
            resumen=str(data.get("resumen") or ""),
            columna_llave_sugerida=(str(data["columna_llave_sugerida"]) if data.get("columna_llave_sugerida") else None),
            tipo_entidad_sugerido=str(data.get("tipo_entidad_sugerido") or "general"),
            propuestas=[PropuestaVariable.from_dict(p) for p in (data.get("propuestas") or [])],
            rechazadas=[dict(r) for r in (data.get("rechazadas") or [])],
            avisos_fuga_temporal=[str(a) for a in (data.get("avisos_fuga_temporal") or [])],
            llm=dict(data.get("llm") or {}),
        )


def _es_id_opaco(nombre: str, s: pd.Series) -> bool:
    v = s.dropna()
    if v.empty:
        return True
    if dm._ID_NAME.search(str(nombre)) and v.nunique() >= 0.8 * len(v):
        return True
    as_str = v.astype(str).str.strip()
    # Códigos tipo "A001", "USR-9921", "984231"
    parecen_codigos = as_str.str.fullmatch(r"[A-Za-z]{0,4}[-_]?\d{3,}|[0-9a-fA-F-]{8,}").mean()
    if parecen_codigos >= 0.8 and v.nunique() >= 0.8 * len(v):
        return True
    return False


def _es_fecha_serie(nombre: str, s: pd.Series) -> bool:
    n_norm = norm_texto(nombre)
    if any(k in n_norm.split() for k in ("fecha", "date", "anio", "ano", "year", "mes", "month")):
        return True
    v = s.dropna().astype(str)
    if v.empty:
        return False
    return bool(v.str.match(dm._DATE_SHAPE).mean() >= dm.DATE_PARSE_THRESHOLD)


def _clasificar_tipo_entidad(nombre_col: str, muestra: Sequence[str]) -> str:
    n_norm = norm_texto(nombre_col)
    for tipo, pistas in _ENTIDAD_PISTAS:
        if any(p in n_norm for p in pistas):
            return tipo
    sample_txt = " ".join(norm_texto(x) for x in muestra[:10])
    for tipo, pistas in _ENTIDAD_PISTAS:
        if any(p in sample_txt for p in pistas):
            return tipo
    return "general"


def detectar_columnas_entidad(
    df: pd.DataFrame,
    target: str | None = None,
    exclude: Sequence[str] | None = None,
) -> list[tuple[str, str, float]]:
    """Detecta columnas con nombres reales de entidades enlazables (no IDs opacos ni números)."""
    excl = {str(c) for c in (exclude or ())}
    if target:
        excl.add(str(target))
    candidatos: list[tuple[str, str, float, float]] = []
    for col in df.columns:
        col_s = str(col)
        if col_s in excl:
            continue
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            continue
        v = s.dropna()
        if len(v) < 2 or v.nunique() < 2:
            continue
        num = pd.to_numeric(v, errors="coerce")
        if num.notna().mean() >= dm.NUMERIC_COERCE_THRESHOLD:
            continue
        if _es_id_opaco(col_s, s) or _es_fecha_serie(col_s, s):
            continue
        as_str = v.astype(str).str.strip()
        con_letras = as_str.str.contains(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]{2,}", regex=True).mean()
        if con_letras < 0.8:
            continue
        ratio_unico = float(v.nunique() / max(1, len(v)))
        tipo = _clasificar_tipo_entidad(col_s, as_str.unique()[:10].tolist())
        # Prioriza columnas reconocidas por tipo de entidad y con buena variedad de entidades
        prioridad = (1.0 if tipo != "general" else 0.3) + ratio_unico
        candidatos.append((col_s, tipo, ratio_unico, prioridad))
    candidatos.sort(key=lambda item: item[3], reverse=True)
    return [(c, t, r) for c, t, r, _ in candidatos]


def _columnas_fecha(
    df: pd.DataFrame, target: str | None = None, exclude: Sequence[str] | None = None
) -> list[str]:
    excl = {str(c) for c in (exclude or ())}
    if target:
        excl.add(str(target))
    return [str(c) for c in df.columns if str(c) not in excl and _es_fecha_serie(str(c), df[c])]


def _features_utiles(
    df: pd.DataFrame, target: str | None = None, exclude: Sequence[str] | None = None
) -> list[str]:
    """Columnas que realmente llegarían como features útiles a ``data_manager``."""
    excl = {str(c) for c in (exclude or ())}
    if target:
        excl.add(str(target))
    utiles: list[str] = []
    for col in df.columns:
        col_s = str(col)
        if col_s in excl:
            continue
        s = df[col]
        if s.isna().mean() > 0.5:
            continue
        v = s.dropna()
        if v.nunique() <= 1:
            continue
        if _es_id_opaco(col_s, s):
            continue
        # Texto libre o de entidad con >= 90% valores únicos: data_manager lo descarta como ID de texto
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            num = pd.to_numeric(v, errors="coerce")
            if num.notna().mean() < dm.NUMERIC_COERCE_THRESHOLD and not _es_fecha_serie(col_s, s):
                if v.nunique() / max(1, len(v)) >= dm.ID_UNIQUE_FRAC and len(v) >= 5:
                    continue
        utiles.append(col_s)
    return utiles


def _pregunta_cubierta_por_columnas(pregunta: str, columnas: Sequence[str]) -> list[str]:
    """Devuelve columnas existentes cuyos tokens semánticos ya cubren lo consultado en ``pregunta``."""
    q_tokens = set(tokens_significativos(pregunta))
    if not q_tokens:
        return []
    # Ignora palabras genéricas de consulta que suelen aparecer junto al nombre de entidad
    genericas = {"cual", "datos", "informacion", "valor", "tengo", "dataset", "modelo", "red", "predecir"}
    especificos = q_tokens - genericas
    cubiertas: list[str] = []
    for col in columnas:
        c_tokens = set(tokens_significativos(col))
        if c_tokens and (c_tokens & especificos):
            # Si la pregunta solo menciona el nombre de la columna entidad (ej. "de cada país"), no cubre el atributo buscado
            cubiertas.append(str(col))
    # Verifica si hay algún atributo del catálogo explícitamente pedido que NO esté en columnas existentes
    for spec in _CATALOGO_ATRIBUTOS.values():
        pide_attr = any(any(tok in norm_texto(pregunta) for tok in [kw]) for kw in spec["keywords"])
        if pide_attr:
            attr_tokens = set(tokens_significativos(" ".join(spec["keywords"])))
            ya_existe = any(bool(set(tokens_significativos(c)) & attr_tokens) for c in columnas)
            if not ya_existe:
                return []
    # Si al menos un concepto de atributo específico coincide con una columna no-entidad, está cubierta
    return cubiertas


def _propuesta_desde_catalogo(
    clave_attr: str,
    columna_llave: str | None,
    tipo_entidad: str,
    justificacion: str,
    tiene_fechas: bool,
) -> PropuestaVariable:
    spec = _CATALOGO_ATRIBUTOS[clave_attr]
    riesgo: RiesgoTemporal = spec["riesgo_fuga_temporal"]
    motivo_fuga = spec["motivo_fuga"]
    if tiene_fechas and riesgo == "bajo" and clave_attr in {"recaudacion", "vistas_trailer", "ingresos", "empleados"}:
        riesgo = "alto"
    if tiene_fechas and not motivo_fuga and riesgo != "bajo":
        motivo_fuga = "El dataset contiene columna de fecha/año; confirma que el dato externo no sea posterior al registro."
    return PropuestaVariable(
        nombre_columna=spec["nombre_columna"],
        descripcion=spec["descripcion"],
        columna_llave=columna_llave,
        tipo_entidad=tipo_entidad,
        tipo_dato=spec["tipo_dato"],
        unidad=spec["unidad"],
        justificacion_relevancia=justificacion,
        score_relevancia=float(spec["score"]),
        riesgo_fuga_temporal=riesgo,
        motivo_fuga_temporal=motivo_fuga,
        fuente_sugerida="wikipedia" if columna_llave else "url_publica",
        palabras_clave_busqueda=list(spec["keywords"]),
    )


def _es_fuga_objetivo(prop: PropuestaVariable, target: str | None) -> bool:
    if not target:
        return False
    t_toks = set(tokens_significativos(target))
    if not t_toks:
        return False
    p_toks = set(tokens_significativos(prop.nombre_columna.removeprefix("ext_")))
    d_toks = set(tokens_significativos(prop.descripcion))
    k_toks = set(tokens_significativos(" ".join(prop.palabras_clave_busqueda)))
    return bool(t_toks & p_toks) or bool(t_toks & k_toks) or (len(t_toks & d_toks) >= len(t_toks))


def _colisiona_columna(prop: PropuestaVariable, columnas_existentes: Sequence[str]) -> bool:
    p_norm = norm_texto(prop.nombre_columna.removeprefix("ext_"))
    p_toks = set(tokens_significativos(prop.nombre_columna.removeprefix("ext_")))
    for col in columnas_existentes:
        c_norm = norm_texto(col)
        c_toks = set(tokens_significativos(col))
        if p_norm == c_norm or (p_toks and c_toks and p_toks == c_toks):
            return True
    return False


def _filtrar_propuestas(
    candidatas: Sequence[PropuestaVariable],
    df: pd.DataFrame,
    target: str | None,
) -> tuple[list[PropuestaVariable], list[dict[str, str]], list[str]]:
    """Filtro duro anti-ruido y anti-leakage antes de mostrar propuestas al usuario."""
    aceptadas: list[PropuestaVariable] = []
    rechazadas: list[dict[str, str]] = []
    avisos_fuga: list[str] = []
    vistas: set[str] = set()
    cols = [str(c) for c in df.columns]

    for prop in candidatas:
        if prop.nombre_columna in vistas:
            continue
        if _es_fuga_objetivo(prop, target):
            rechazadas.append(
                {
                    "columna": prop.nombre_columna,
                    "motivo": f"posible_fuga_de_objetivo: coincide semánticamente con '{target}'.",
                }
            )
            continue
        if _colisiona_columna(prop, cols):
            rechazadas.append(
                {
                    "columna": prop.nombre_columna,
                    "motivo": "duplicada: el dataset ya contiene una columna equivalente.",
                }
            )
            continue
        if prop.score_relevancia < MIN_RELEVANCIA or not prop.justificacion_relevancia.strip():
            rechazadas.append(
                {
                    "columna": prop.nombre_columna,
                    "motivo": f"relevancia_insuficiente ({prop.score_relevancia:.2f} < {MIN_RELEVANCIA:.2f}).",
                }
            )
            continue
        vistas.add(prop.nombre_columna)
        aceptadas.append(prop)
        if prop.riesgo_fuga_temporal in ("medio", "alto") and prop.motivo_fuga_temporal:
            avisos_fuga.append(f"{prop.nombre_columna} (riesgo {prop.riesgo_fuga_temporal}): {prop.motivo_fuga_temporal}")
    return aceptadas, rechazadas, avisos_fuga


_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "necesita_enriquecimiento": {"type": "boolean"},
        "resumen": {"type": "string"},
        "propuestas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nombre_columna": {"type": "string"},
                    "descripcion": {"type": "string"},
                    "columna_llave": {"type": ["string", "null"]},
                    "tipo_entidad": {"type": "string"},
                    "tipo_dato": {"type": "string", "enum": ["numerica", "categorica"]},
                    "unidad": {"type": "string"},
                    "justificacion_relevancia": {"type": "string"},
                    "score_relevancia": {"type": "number", "minimum": 0, "maximum": 1},
                    "riesgo_fuga_temporal": {"type": "string", "enum": ["bajo", "medio", "alto"]},
                    "motivo_fuga_temporal": {"type": "string"},
                    "palabras_clave_busqueda": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "nombre_columna",
                    "descripcion",
                    "tipo_entidad",
                    "tipo_dato",
                    "justificacion_relevancia",
                    "score_relevancia",
                ],
            },
        },
    },
    "required": ["necesita_enriquecimiento", "resumen", "propuestas"],
}

_PLAN_SYSTEM = (
    "Eres un científico de datos que evalúa si un dataset necesita variables externas ANTES de buscar en la web. "
    "Reglas estrictas:\n"
    "1. Si el dataset ya tiene suficientes variables o ya contiene lo que responde la pregunta, devuelve "
    "necesita_enriquecimiento=false y propuestas=[].\n"
    "2. Nunca propongas variables solo porque compartan palabras o nombres parecidos con la tabla: exige relación "
    "causal/predictiva clara con el objetivo o respuesta directa a la pregunta.\n"
    "3. Nunca propongas variables equivalentes al objetivo (fuga de target).\n"
    "4. Advierte el riesgo de fuga temporal si un dato web actual puede ser posterior a las filas.\n"
    "Devuelve SOLO JSON válido según el esquema."
)


def _proponer_con_ollama(
    df: pd.DataFrame,
    target: str | None,
    pregunta: str,
    modo: ModoEnriquecimiento,
    llave: str | None,
    tipo_entidad: str,
) -> tuple[list[PropuestaVariable] | None, str | None, dict[str, Any]]:
    provider = resolve_provider()
    if provider != "ollama":
        return None, None, {"provider": "reglas", "motivo": "modo mock"}
    if not ollama_healthy():
        return None, None, {"provider": "reglas", "motivo": "Ollama no disponible"}
    perfil = perfil_dataset(df, target)
    payload = {
        "modo_detectado": modo,
        "pregunta_usuario": pregunta or None,
        "columna_llave_sugerida": llave,
        "tipo_entidad": tipo_entidad,
        "perfil": perfil,
    }
    try:
        raw, model = _chat(_PLAN_SYSTEM, json.dumps(payload, ensure_ascii=False, default=str), _PLAN_SCHEMA, 700)
    except Exception as exc:
        return None, None, {"provider": "reglas", "motivo": f"falló Ollama ({type(exc).__name__})"}
    if not isinstance(raw, dict):
        return None, None, {"provider": "reglas", "motivo": "respuesta JSON inválida"}
    if not raw.get("necesita_enriquecimiento"):
        return [], str(raw.get("resumen") or "").strip(), {"provider": "ollama", "model": model}
    props = []
    for item in raw.get("propuestas") or []:
        if not isinstance(item, dict):
            continue
        p = PropuestaVariable.from_dict(item)
        if not p.columna_llave and llave:
            p.columna_llave = llave
        if not p.palabras_clave_busqueda:
            p.palabras_clave_busqueda = tokens_significativos(p.nombre_columna.removeprefix("ext_") + " " + p.descripcion)
        props.append(p)
    return props, str(raw.get("resumen") or "").strip(), {"provider": "ollama", "model": model}


def evaluar_suficiencia(
    df: pd.DataFrame,
    target: str | None = None,
    pregunta: str = "",
    exclude: Sequence[str] | None = None,
) -> PlanEnriquecimiento:
    """Evalúa si el dataset necesita datos externos y propone solo variables estrictamente relevantes."""
    pregunta_clean = (pregunta or "").strip()
    entidades = detectar_columnas_entidad(df, target=target, exclude=exclude)
    llave = entidades[0][0] if entidades else None
    tipo_entidad = entidades[0][1] if entidades else "general"
    fechas = _columnas_fecha(df, target=target, exclude=exclude)
    tiene_fechas = bool(fechas)
    utiles = _features_utiles(df, target=target, exclude=exclude)

    # Caso A: pregunta específica del usuario
    if pregunta_clean:
        cols_candidatas = [str(c) for c in df.columns if c not in set(exclude or ())]
        # Excluir la mera columna llave de entidades como "cubierta" a menos que coincida con un atributo pedido
        no_llaves = [c for c in cols_candidatas if c != llave]
        cubiertas = _pregunta_cubierta_por_columnas(pregunta_clean, no_llaves)
        if cubiertas:
            return PlanEnriquecimiento(
                modo="suficiente",
                necesita_enriquecimiento=False,
                resumen=(
                    f"Las columnas actuales ({', '.join(cubiertas[:4])}) ya cubren tu pregunta; "
                    "no hace falta buscar datos externos."
                ),
                columna_llave_sugerida=llave,
                tipo_entidad_sugerido=tipo_entidad,
                llm={"provider": "reglas", "motivo": "pregunta cubierta localmente"},
            )

        # Buscar atributos del catálogo que respondan exactamente la pregunta
        p_norm = norm_texto(pregunta_clean)
        candidatas: list[PropuestaVariable] = []
        for clave, spec in _CATALOGO_ATRIBUTOS.items():
            if any(kw in p_norm for kw in spec["keywords"]):
                just = (
                    f"Responde directamente la pregunta del usuario sobre '{llave or 'las filas'}' "
                    f"aportando '{spec['descripcion'].lower()}'."
                )
                candidatas.append(_propuesta_desde_catalogo(clave, llave, tipo_entidad, just, tiene_fechas))

        llm_props, llm_resumen, meta = _proponer_con_ollama(df, target, pregunta_clean, "responder_pregunta", llave, tipo_entidad)
        if llm_props is not None:
            # Fusionar Ollama manteniendo primero las coincidencias exactas deterministas si existen
            candidatas = candidatas or llm_props
        aceptadas, rechazadas, avisos_fuga = _filtrar_propuestas(candidatas, df, target)
        if not aceptadas:
            # Pregunta legítima que requiere fuente externa libre (p. ej. URL pública provista por usuario)
            toks = tokens_significativos(pregunta_clean)[:4]
            nombre_libre = slug_columna("_".join(toks) if toks else "dato_pregunta")
            prop_libre = PropuestaVariable(
                nombre_columna=nombre_libre,
                descripcion=f"Atributo externo para responder: {pregunta_clean}",
                columna_llave=llave,
                tipo_entidad=tipo_entidad,
                tipo_dato="numerica" if any(k in p_norm for k in ("cuanto", "cuantos", "numero", "total", "monto", "vistas", "tasa")) else "categorica",
                justificacion_relevancia=f"Extrae específicamente el concepto solicitado en la pregunta: «{pregunta_clean}».",
                score_relevancia=0.80,
                riesgo_fuga_temporal="medio" if tiene_fechas else "bajo",
                motivo_fuga_temporal=(
                    "Verifica que la fuente externa corresponda al periodo de tus registros." if tiene_fechas else ""
                ),
                fuente_sugerida="wikipedia" if llave else "url_publica",
                palabras_clave_busqueda=toks,
            )
            aceptadas, extra_rech, extra_avisos = _filtrar_propuestas([prop_libre], df, target)
            rechazadas.extend(extra_rech)
            avisos_fuga.extend(extra_avisos)

        if not aceptadas:
            return PlanEnriquecimiento(
                modo="suficiente",
                necesita_enriquecimiento=False,
                resumen=(
                    "No se aceptaron variables externas para esa pregunta porque colisionaban con columnas existentes "
                    "o presentaban riesgo de fuga directa hacia el objetivo."
                ),
                columna_llave_sugerida=llave,
                tipo_entidad_sugerido=tipo_entidad,
                rechazadas=rechazadas,
                avisos_fuga_temporal=avisos_fuga,
                llm=meta,
            )
        return PlanEnriquecimiento(
            modo="responder_pregunta",
            necesita_enriquecimiento=True,
            resumen=llm_resumen
            or (
                f"Tu dataset no contiene el dato para responder «{pregunta_clean}». "
                f"Propongo extraer {len(aceptadas)} variable(s) verificada(s)"
                + (f" usando la columna «{llave}» ({tipo_entidad})." if llave else " desde una URL pública.")
            ),
            columna_llave_sugerida=llave,
            tipo_entidad_sugerido=tipo_entidad,
            propuestas=aceptadas,
            rechazadas=rechazadas,
            avisos_fuga_temporal=avisos_fuga,
            llm=meta,
        )

    # Caso B: sin pregunta → evaluar si faltan features predictivas para entrenar
    if len(utiles) >= 4 or (len(utiles) >= 3 and llave is None):
        return PlanEnriquecimiento(
            modo="suficiente",
            necesita_enriquecimiento=False,
            resumen=(
                f"El dataset ya cuenta con {len(utiles)} variables útiles para entrenar "
                f"({', '.join(utiles[:5])}{'…' if len(utiles) > 5 else ''}). "
                "Agregar columnas externas sin una pregunta específica podría añadir ruido."
            ),
            columna_llave_sugerida=llave,
            tipo_entidad_sugerido=tipo_entidad,
            llm={"provider": "reglas", "motivo": "features suficientes"},
        )

    candidatas = []
    if llave is not None:
        claves = _ENTIDAD_DEFAULT_ATRIBUTOS.get(tipo_entidad, _ENTIDAD_DEFAULT_ATRIBUTOS["general"])
        for clave in claves:
            spec = _CATALOGO_ATRIBUTOS[clave]
            just = (
                f"El dataset solo tiene {len(utiles)} variable(s) útil(es); «{spec['nombre_columna']}» "
                f"convierte la entidad «{llave}» ({tipo_entidad}) en señal predictiva para «{target or 'el objetivo'}»."
            )
            candidatas.append(_propuesta_desde_catalogo(clave, llave, tipo_entidad, just, tiene_fechas))

    llm_props, llm_resumen, meta = _proponer_con_ollama(df, target, "", "mejorar_train", llave, tipo_entidad)
    if llm_props:
        candidatas = llm_props

    aceptadas, rechazadas, avisos_fuga = _filtrar_propuestas(candidatas, df, target)
    if not aceptadas:
        return PlanEnriquecimiento(
            modo="suficiente",
            necesita_enriquecimiento=False,
            resumen=(
                f"Aunque hay pocas variables útiles ({len(utiles)}), no se detectó una columna de entidad enlazable "
                "con Wikipedia o las candidatas representaban fuga hacia el objetivo. Puedes proveer una URL pública con tabla."
            ),
            columna_llave_sugerida=llave,
            tipo_entidad_sugerido=tipo_entidad,
            rechazadas=rechazadas,
            avisos_fuga_temporal=avisos_fuga,
            llm=meta,
        )

    return PlanEnriquecimiento(
        modo="mejorar_train",
        necesita_enriquecimiento=True,
        resumen=llm_resumen
        or (
            f"El dataset solo tiene {len(utiles)} variable(s) predictiva(s) utilizable(s). "
            f"Usando «{llave}» ({tipo_entidad}) se proponen {len(aceptadas)} variables externas con relación "
            f"causal hacia «{target or 'el objetivo'}»."
        ),
        columna_llave_sugerida=llave,
        tipo_entidad_sugerido=tipo_entidad,
        propuestas=aceptadas,
        rechazadas=rechazadas,
        avisos_fuga_temporal=avisos_fuga,
        llm=meta,
    )
