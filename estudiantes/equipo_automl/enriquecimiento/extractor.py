"""Verificación estricta de entidad/dominio y extracción anclada contra alucinaciones.

Tres compuertas antes de aceptar cualquier dato externo en el dataset:
1. **Verificación de documento y desambiguación** (``verificar_documento_relevante``): rechaza
   páginas de desambiguación y homónimos de otro dominio (ej. «Avatar (hinduismo)» cuando se
   buscan películas, o el planeta «Mercurio» cuando se buscan empresas).
2. **Extracción anclada a evidencia** (``extraer_valor_verificado``): toda cifra o categoría
   extraída (por infobox, Ollama o reglas) debe quedar respaldada por una cita real presente en el
   documento; si el LLM inventa la cita o el valor, se descarta como ``NaN``.
3. **Compuerta de calidad por columna** (``evaluar_calidad_columna``): rechaza columnas con baja
   cobertura (``< min_cobertura``) o sin variación (constantes), y avisa si casi duplican al objetivo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from asistente.decision import numeros_permitidos
from enriquecimiento.diagnostico import PropuestaVariable, norm_texto, tokens_significativos
from enriquecimiento.fuentes import DocumentoWeb
from intake.llm_client import _chat, ollama_healthy, resolve_provider

EstadoExtraccion = Literal[
    "verificado",
    "no_encontrado",
    "rechazado_homonimo",
    "rechazado_sin_evidencia",
    "error_fuente",
]

_DOMINIO_PISTAS: dict[str, tuple[str, ...]] = {
    "pelicula": (
        "pelicula", "film", "cine", "director", "dirigida", "estreno", "taquilla", "actor", "actriz",
        "protagonizada", "guion", "cinematografica", "box office", "movie", "duracion", "presupuesto",
    ),
    "pais": (
        "pais", "republica", "estado soberano", "capital", "poblacion", "habitantes", "territorio",
        "continente", "moneda", "gobierno", "superficie", "country", "sovereign", "pib",
    ),
    "ciudad": (
        "ciudad", "municipio", "localidad", "capital", "habitantes", "poblacion", "metropolitana",
        "alcaldia", "urbana", "city", "municipality", "superficie",
    ),
    "empresa": (
        "empresa", "compania", "corporacion", "fundada", "sede", "ingresos", "industria",
        "multinacional", "company", "corporation", "empleados", "sector", "negocio",
    ),
    "libro": (
        "libro", "novela", "autor", "escrito por", "editorial", "publicacion", "obra literaria",
        "novel", "book", "paginas",
    ),
    "universidad": (
        "universidad", "educativa", "campus", "facultad", "estudiantes", "rector", "university",
    ),
}

_CONTRADICCIONES_DOMINIO: dict[str, tuple[str, ...]] = {
    "pelicula": ("hinduismo", "deidad", "mitologia", "reencarnacion", "dios vishnu", "planeta", "elemento quimico", "videojuego de arcade"),
    "empresa": ("planeta", "sistema solar", "elemento quimico", "numero atomico", "mitologia", "dios romano", "rio de"),
    "pais": ("pelicula", "album musical", "cancion de", "videojuego"),
    "ciudad": ("elemento quimico", "numero atomico", "planeta"),
    "libro": ("planeta", "elemento quimico", "club de futbol"),
    "universidad": ("planeta", "elemento quimico", "mitologia"),
}

_INFOBOX_SINONIMOS: dict[str, tuple[str, ...]] = {
    "ext_poblacion": ("poblacion", "population", "habitantes"),
    "ext_pib_usd": ("pib", "gdp", "producto interno bruto"),
    "ext_superficie_km2": ("superficie", "area", "total"),
    "ext_capital": ("capital",),
    "ext_idioma_oficial": ("idioma", "lengua", "language"),
    "ext_anio_estreno": ("estreno", "lanzamiento", "release", "fecha de estreno"),
    "ext_duracion_min": ("duracion", "runtime"),
    "ext_presupuesto_usd": ("presupuesto", "budget"),
    "ext_genero": ("genero", "genre"),
    "ext_director": ("direccion", "director", "dirigida por"),
    "ext_recaudacion_usd": ("recaudacion", "taquilla", "box office"),
    "ext_anio_fundacion": ("fundacion", "founded", "creacion"),
    "ext_empleados": ("empleados", "employees", "plantilla"),
    "ext_ingresos_usd": ("ingresos", "revenue", "facturacion"),
    "ext_sector": ("sector", "industria", "industry"),
    "ext_sede": ("sede", "headquarters"),
    "ext_autor": ("autor", "author"),
    "ext_estudiantes": ("estudiantes", "alumnos", "students", "matricula"),
}

_NUM_RE = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:\s\d{3})+|\d+(?:[.,]\d+)*)")


@dataclass
class VerificacionDocumento:
    """Resultado de verificar si un documento web corresponde a la entidad buscada."""

    corresponde: bool
    confianza: float
    motivo: str
    fuente: str = "reglas"


@dataclass
class ValorExtraido:
    """Dato numérico o categórico extraído con cita textual y URL de respaldo."""

    valor: Any
    estado: EstadoExtraccion
    cita: str = ""
    url: str = ""
    motivo: str = ""


def _parse_numero(raw: Any) -> float | None:
    """Convierte cadenas con separadores de miles ES/EN y multiplicadores en ``float``."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) if np.isfinite(float(raw)) else None
    txt = str(raw or "").strip()
    if not txt:
        return None
    low = norm_texto(txt)
    factor = 1.0
    if any(w in low for w in ("mil millones", "billones", "billion")):
        factor = 1e9
    elif any(w in low for w in ("millones", "millon", "million")):
        factor = 1e6
    elif re.search(r"\bmil\b|\bthousand\b", low):
        factor = 1e3

    m = _NUM_RE.search(txt)
    if not m:
        return None
    num_s = m.group(0).strip().replace(" ", "")
    # Determinar separador decimal vs miles
    if "," in num_s and "." in num_s:
        if num_s.rfind(",") > num_s.rfind("."):
            num_s = num_s.replace(".", "").replace(",", ".")
        else:
            num_s = num_s.replace(",", "")
    elif "," in num_s:
        partes = num_s.split(",")
        if all(len(p) == 3 for p in partes[1:]) and len(partes) >= 2:
            num_s = "".join(partes)
        else:
            num_s = num_s.replace(",", ".")
    elif "." in num_s:
        partes = num_s.split(".")
        if all(len(p) == 3 for p in partes[1:]) and len(partes) >= 2 and (len(partes) > 2 or factor == 1.0):
            num_s = "".join(partes)
    try:
        val = float(num_s) * factor
    except ValueError:
        return None
    return val if np.isfinite(val) else None


def _entity_match(doc: DocumentoWeb, entidad: str) -> bool:
    ent_toks = [t for t in norm_texto(entidad).split() if len(t) >= 2]
    if not ent_toks:
        return True
    head_norm = norm_texto(f"{doc.titulo} {doc.texto[:700]}")
    hits = sum(1 for t in ent_toks if t in head_norm)
    return hits >= max(1, (len(ent_toks) + 1) // 2)


_VERIFICAR_SCHEMA = {
    "type": "object",
    "properties": {
        "corresponde": {"type": "boolean"},
        "confianza": {"type": "number", "minimum": 0, "maximum": 1},
        "motivo": {"type": "string"},
    },
    "required": ["corresponde", "confianza", "motivo"],
}


def verificar_documento_relevante(
    doc: DocumentoWeb,
    entidad: str,
    propuesta: PropuestaVariable,
) -> VerificacionDocumento:
    """Verifica estrictamente que el documento corresponde a la entidad y dominio esperados."""
    if not (doc.texto or "").strip():
        return VerificacionDocumento(False, 0.0, "documento_vacio")
    if doc.tipo_pagina == "disambiguation":
        return VerificacionDocumento(False, 0.0, "pagina_desambiguacion")
    if not _entity_match(doc, entidad):
        return VerificacionDocumento(False, 0.1, "entidad_no_coincide_en_titulo_ni_inicio")

    tipo = (propuesta.tipo_entidad or "general").lower()
    cuerpo_norm = norm_texto(f"{doc.titulo} {doc.texto[:2500]} {' '.join(doc.infobox.keys())}")
    pistas = _DOMINIO_PISTAS.get(tipo, ())
    contras = _CONTRADICCIONES_DOMINIO.get(tipo, ())

    n_pistas = sum(1 for p in pistas if p in cuerpo_norm)
    n_contras = sum(1 for c in contras if c in cuerpo_norm)

    if n_contras > 0 and n_pistas == 0:
        return VerificacionDocumento(False, 0.05, f"homonimo_otro_dominio (esperado: {tipo})")
    if tipo != "general" and pistas and n_pistas == 0:
        return VerificacionDocumento(False, 0.2, f"sin_senales_del_tipo_esperado ({tipo})")

    conf_reglas = min(0.95, 0.55 + 0.12 * n_pistas) if pistas else 0.72
    if resolve_provider() == "ollama" and ollama_healthy():
        user = json.dumps(
            {
                "entidad_buscada": entidad,
                "tipo_entidad_esperado": tipo,
                "atributo_objetivo": propuesta.descripcion,
                "titulo_documento": doc.titulo,
                "extracto": doc.texto[:1800],
            },
            ensure_ascii=False,
        )
        try:
            res, _ = _chat(
                "Determina si el documento trata exactamente sobre la entidad y tipo_entidad_esperado "
                "(no un homónimo ni una lista). Responde SOLO JSON.",
                user,
                _VERIFICAR_SCHEMA,
                160,
            )
            ok_llm = bool((res or {}).get("corresponde"))
            conf_llm = float((res or {}).get("confianza") or 0.0)
            motivo_llm = str((res or {}).get("motivo") or "").strip() or "verificado_ollama"
            if not ok_llm or conf_llm < 0.70:
                return VerificacionDocumento(False, conf_llm, motivo_llm, fuente="ollama")
            return VerificacionDocumento(True, conf_llm, motivo_llm, fuente="ollama")
        except Exception:
            pass

    return VerificacionDocumento(True, conf_reglas, f"coincide_entidad_y_dominio ({tipo})", fuente="reglas")


def _cita_en_texto(cita: str, texto_doc: str) -> bool:
    c_norm = norm_texto(cita)
    t_norm = norm_texto(texto_doc)
    if not c_norm or not t_norm:
        return False
    if c_norm in t_norm:
        return True
    toks = c_norm.split()
    if len(toks) < 3:
        return c_norm in t_norm
    presentes = sum(1 for tok in toks if tok in t_norm)
    return (presentes / len(toks)) >= 0.85


def _valor_anclado_en_cita(valor: Any, tipo_dato: str, cita: str, texto_doc: str) -> bool:
    if valor is None:
        return False
    if tipo_dato == "numerica":
        num = _parse_numero(valor)
        if num is None:
            return False
        fuente = f"{cita} {texto_doc[:4000]}"
        permitidos = set()
        # Extraer números crudos de la cita y verificar coincidencia directa o con factor de escala presente en cita
        for raw_m in _NUM_RE.findall(cita):
            n_base = _parse_numero(raw_m)
            if n_base is not None:
                permitidos.add(n_base)
        cita_norm = norm_texto(cita)
        factores = [1.0]
        if any(w in cita_norm for w in ("millones", "millon", "million")):
            factores.append(1e6)
        if any(w in cita_norm for w in ("mil millones", "billones", "billion")):
            factores.append(1e9)
        if re.search(r"\bmil\b|\bthousand\b", cita_norm):
            factores.append(1e3)
        expandidos = {p * f for p in permitidos for f in factores} | numeros_permitidos(fuente)
        return any(abs(num - p) <= max(0.051, 0.01 * abs(p)) for p in expandidos)

    # Categórica: al menos la frase o sus tokens significativos están en la cita/texto
    v_toks = tokens_significativos(valor)
    if not v_toks:
        return norm_texto(valor) in norm_texto(cita)
    cita_norm = norm_texto(cita)
    return all(tok in cita_norm for tok in v_toks)


def _limpiar_categorica(texto: str) -> str | None:
    limpio = re.sub(r"\[\d+\]", "", str(texto or "")).strip(" .,:;\t\n")
    limpio = re.split(r"[,;(\n]", limpio)[0].strip()
    if not limpio or len(limpio) > 60:
        return None
    return limpio


def _extraer_desde_infobox(doc: DocumentoWeb, propuesta: PropuestaVariable) -> ValorExtraido | None:
    if not doc.infobox:
        return None
    claves = list(_INFOBOX_SINONIMOS.get(propuesta.nombre_columna, ())) + [
        norm_texto(k) for k in propuesta.palabras_clave_busqueda
    ]
    claves = [c for c in dict.fromkeys(claves) if c]
    for k, v in doc.infobox.items():
        k_norm = norm_texto(k)
        if not any(cl in k_norm for cl in claves):
            continue
        if propuesta.tipo_dato == "numerica":
            val = _parse_numero(v)
            if val is not None:
                return ValorExtraido(val, "verificado", cita=f"{k}: {v}", url=doc.url, motivo="infobox")
        else:
            val_cat = _limpiar_categorica(v)
            if val_cat:
                return ValorExtraido(val_cat, "verificado", cita=f"{k}: {v}", url=doc.url, motivo="infobox")
    return None


def _extraer_por_reglas_texto(doc: DocumentoWeb, propuesta: PropuestaVariable) -> ValorExtraido:
    texto = doc.texto or ""
    nombre = propuesta.nombre_columna
    patrones_num: dict[str, list[str]] = {
        "ext_poblacion": [
            r"(?:poblaci[oó]n(?:\s+total)?|habitantes|population(?:\s+of)?)\s*(?:de|es|fue|era|is|of|:)?\s*(?:aproximadamente\s+)?(\d[\d.,\s]*(?:\s*(?:mil\s+millones|millones|mill[oó]n|mil|million|billion|thousand))?)",
            r"(\d[\d.,\s]*(?:\s*(?:millones|million|mil))?)\s+de\s+habitantes",
        ],
        "ext_duracion_min": [
            r"(?:duraci[oó]n|runtime)\s*(?:de|:)?\s*(\d{2,3})\s*(?:minutos|min\b|minutes)",
            r"dura\s+(\d{2,3})\s*(?:minutos|min\b)",
        ],
        "ext_presupuesto_usd": [
            r"(?:presupuesto|budget)\s*(?:de|fue|era|was|of|:)?\s*(?:US\$|\$|USD)?\s*(\d[\d.,\s]*(?:\s*(?:millones|million|mil))?)",
        ],
        "ext_recaudacion_usd": [
            r"(?:recaud[oó]|recaudaci[oó]n|taquilla|box\s*office)\s*(?:de|fue|super[oó]|alcanc[oó]|:)?\s*(?:US\$|\$|USD)?\s*(\d[\d.,\s]*(?:\s*(?:mil\s+millones|millones|million|billion))?)",
        ],
        "ext_superficie_km2": [
            r"(?:superficie|area|extensi[oó]n)\s*(?:total|de|es|:)?\s*(\d[\d.,\s]+)\s*km",
        ],
        "ext_pib_usd": [
            r"(?:pib|gdp)\s*(?:nominal)?\s*(?:de|es|fue|:)?\s*(?:US\$|\$|USD)?\s*(\d[\d.,\s]*(?:\s*(?:mil\s+millones|billones|millones|trillion|billion|million))?)",
        ],
        "ext_anio_estreno": [
            r"(?:estrenada|estreno|released|lanzada)\s+(?:en\s+|in\s+|el\s+\d+\s+de\s+[a-z]+\s+de\s+)?(19\d{2}|20\d{2})",
        ],
        "ext_anio_fundacion": [
            r"(?:fundada|creada|founded)\s+(?:en\s+|in\s+)?(1[5-9]\d{2}|20\d{2})",
        ],
        "ext_empleados": [
            r"(\d[\d.,\s]*(?:\s*(?:mil|millones))?)\s+(?:empleados|trabajadores|employees)",
        ],
        "ext_estudiantes": [
            r"(\d[\d.,\s]*(?:\s*mil)?)\s+(?:estudiantes|alumnos|students)",
        ],
        "ext_vistas_trailer": [
            r"(\d[\d.,\s]*(?:\s*(?:millones|mil|million))?)\s+(?:vistas|reproducciones|views)",
        ],
    }
    patrones_cat: dict[str, list[str]] = {
        "ext_capital": [
            r"(?:su\s+)?capital\s+(?:es|of\s+the\s+country\s+is|:)\s*([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚáéíóúÑñ\s-]{2,35}?)(?=[,.;\n]|\s+(?:y|con|es)\b|$)"
        ],
        "ext_genero": [
            r"(?:pel[ií]cula|novela|libro)\s+(?:estadounidense\s+|mexicana\s+)?de\s+([a-záéíóúñ\s-]{3,30}?)(?=[,.;\n]|\s+(?:con|dirigid[oa]|estrenad[oa]|escrit[oa]|protagonizad[oa]|que)\b|$)",
            r"g[eé]nero\s*[:]\s*([A-Za-zÁÉÍÓÚáéíóúÑñ\s-]{3,30}?)(?=[,.;\n]|$)",
        ],
        "ext_director": [
            r"(?:dirigida|directed)\s+(?:por|by)\s+([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚáéíóúÑñ.\s-]{3,40}?)(?=[,.;\n]|\s+(?:y|con|en|estrenad[oa])\b|$)"
        ],
        "ext_autor": [
            r"(?:escrita|escrito|written)\s+(?:por|by)\s+([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚáéíóúÑñ.\s-]{3,40}?)(?=[,.;\n]|\s+(?:y|en|publicad[oa])\b|$)"
        ],
        "ext_sector": [
            r"(?:sector|industria)\s+(?:de(?:l)?\s+)?([a-záéíóúñ\s-]{3,30}?)(?=[,.;\n]|\s+(?:con|fundad[oa]|en|que)\b|$)"
        ],
        "ext_idioma_oficial": [
            r"idioma\s+(?:oficial|principal)\s+(?:es\s+)?([a-záéíóúñ\s-]{3,25}?)(?=[,.;\n]|\s+(?:y|con|en)\b|$)"
        ],
        "ext_sede": [
            r"sede\s+(?:en|principal\s+en)\s+([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚáéíóúÑñ,\s-]{3,40}?)(?=[.;\n]|\s+(?:y|con|fundad[oa])\b|$)"
        ],
    }

    if propuesta.tipo_dato == "numerica":
        for pat in patrones_num.get(nombre, []):
            m = re.search(pat, texto, flags=re.IGNORECASE)
            if m:
                val = _parse_numero(m.group(1))
                if val is not None:
                    return ValorExtraido(val, "verificado", cita=m.group(0).strip(), url=doc.url, motivo="reglas_texto")
        # Búsqueda genérica por palabras clave en ventanas cercanas
        for kw in propuesta.palabras_clave_busqueda:
            kw_esc = re.escape(kw)
            m = re.search(rf"{kw_esc}[^.\n]{{0,35}}?(\d[\d.,\s]*(?:\s*(?:millones|mil))?)", texto, flags=re.IGNORECASE)
            if m:
                val = _parse_numero(m.group(1))
                if val is not None:
                    return ValorExtraido(val, "verificado", cita=m.group(0).strip(), url=doc.url, motivo="reglas_keyword")
    else:
        for pat in patrones_cat.get(nombre, []):
            m = re.search(pat, texto, flags=re.IGNORECASE)
            if m:
                val_cat = _limpiar_categorica(m.group(1))
                if val_cat:
                    return ValorExtraido(val_cat, "verificado", cita=m.group(0).strip(), url=doc.url, motivo="reglas_texto")

    return ValorExtraido(None, "no_encontrado", url=doc.url, motivo="sin_patron_verificable")


_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "encontrado": {"type": "boolean"},
        "relevante": {"type": "boolean"},
        "valor": {"type": ["string", "number", "null"]},
        "cita_exacta": {"type": "string"},
        "motivo": {"type": "string"},
    },
    "required": ["encontrado", "relevante", "valor", "cita_exacta"],
}


def extraer_valor_verificado(
    doc: DocumentoWeb,
    entidad: str,
    propuesta: PropuestaVariable,
) -> ValorExtraido:
    """Extrae un valor SOLO si tiene cita verificable en el documento; si no, devuelve ``None``."""
    desde_info = _extraer_desde_infobox(doc, propuesta)
    if desde_info is not None:
        return desde_info

    if resolve_provider() == "ollama" and ollama_healthy():
        user = json.dumps(
            {
                "entidad": entidad,
                "variable": propuesta.nombre_columna,
                "descripcion": propuesta.descripcion,
                "tipo_dato": propuesta.tipo_dato,
                "unidad": propuesta.unidad,
                "texto_documento": doc.texto[:6000],
            },
            ensure_ascii=False,
        )
        try:
            res, _ = _chat(
                "Extrae ÚNICAMENTE el dato solicitado para la entidad a partir de texto_documento. "
                "Copia en 'cita_exacta' la frase textual exacta del documento donde aparece el dato. "
                "Si no aparece o hay duda, responde encontrado=false y valor=null. Nunca inventes cifras.",
                user,
                _EXTRACT_SCHEMA,
                260,
            )
            if isinstance(res, dict):
                if not res.get("encontrado") or not res.get("relevante") or res.get("valor") is None:
                    return ValorExtraido(None, "no_encontrado", url=doc.url, motivo=str(res.get("motivo") or "no_encontrado"))
                cita = str(res.get("cita_exacta") or "").strip()
                raw_val = res.get("valor")
                if not _cita_en_texto(cita, doc.texto):
                    return ValorExtraido(
                        None,
                        "rechazado_sin_evidencia",
                        cita=cita,
                        url=doc.url,
                        motivo="cita_inexistente_en_documento",
                    )
                if not _valor_anclado_en_cita(raw_val, propuesta.tipo_dato, cita, doc.texto):
                    return ValorExtraido(
                        None,
                        "rechazado_sin_evidencia",
                        cita=cita,
                        url=doc.url,
                        motivo="valor_no_respaldado_por_cita",
                    )
                val_final = _parse_numero(raw_val) if propuesta.tipo_dato == "numerica" else _limpiar_categorica(str(raw_val))
                if val_final is None:
                    return ValorExtraido(None, "rechazado_sin_evidencia", cita=cita, url=doc.url, motivo="valor_inparseable")
                return ValorExtraido(val_final, "verificado", cita=cita, url=doc.url, motivo="ollama_anclado")
        except Exception:
            pass  # Fallback limpio a reglas deterministas

    return _extraer_por_reglas_texto(doc, propuesta)


def evaluar_calidad_columna(
    serie: pd.Series,
    propuesta: PropuestaVariable,
    df_original: pd.DataFrame,
    *,
    target: str | None = None,
    min_cobertura: float = 0.40,
) -> dict[str, Any]:
    """Evalúa si una columna enriquecida aporta señal real o debe rechazarse por baja calidad."""
    n = len(serie)
    verificados = int(serie.notna().sum())
    cobertura = float(verificados / n) if n else 0.0
    distintos = int(serie.dropna().nunique())
    avisos: list[str] = []

    if cobertura < float(min_cobertura):
        return {
            "aceptada": False,
            "motivo_rechazo": f"cobertura_insuficiente ({verificados}/{n} = {cobertura:.0%} < {min_cobertura:.0%})",
            "cobertura": cobertura,
            "verificados": verificados,
            "distintos": distintos,
            "avisos": avisos,
        }
    if distintos < 2:
        return {
            "aceptada": False,
            "motivo_rechazo": f"columna_constante (solo {distintos} valor distinto verificado)",
            "cobertura": cobertura,
            "verificados": verificados,
            "distintos": distintos,
            "avisos": avisos,
        }

    # Checar posible fuga hacia el objetivo
    if target and target in df_original.columns:
        y = df_original[target]
        mask = serie.notna() & y.notna()
        if int(mask.sum()) >= 5:
            x_val = pd.to_numeric(serie[mask], errors="coerce")
            y_num = pd.to_numeric(y[mask], errors="coerce")
            if x_val.notna().mean() >= 0.8 and y_num.notna().mean() >= 0.8:
                both = x_val.notna() & y_num.notna()
                if both.sum() >= 5 and x_val[both].std() > 0 and y_num[both].std() > 0:
                    corr = abs(float(np.corrcoef(x_val[both], y_num[both])[0, 1]))
                    if corr >= 0.98:
                        avisos.append(
                            f"⚠️ '{propuesta.nombre_columna}' tiene correlación {corr:.3f} con '{target}'; "
                            "revisa que no filtre el resultado (posible data leakage)."
                        )

    if propuesta.riesgo_fuga_temporal in ("medio", "alto") and propuesta.motivo_fuga_temporal:
        avisos.append(f"⚠️ Fuga temporal ({propuesta.nombre_columna}): {propuesta.motivo_fuga_temporal}")

    return {
        "aceptada": True,
        "motivo_rechazo": "",
        "cobertura": cobertura,
        "verificados": verificados,
        "distintos": distintos,
        "avisos": avisos,
    }
