"""Orquestador del enriquecimiento externo con verificación de relevancia, caché y auditoría."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from enriquecimiento.diagnostico import (
    PlanEnriquecimiento,
    PropuestaVariable,
    evaluar_suficiencia,
    norm_texto,
    tokens_significativos,
)
from enriquecimiento.extractor import (
    _limpiar_categorica,
    _parse_numero,
    evaluar_calidad_columna,
    extraer_valor_verificado,
    verificar_documento_relevante,
)
from enriquecimiento import fuentes
from enriquecimiento.fuentes import (
    CacheDisco,
    DocumentoWeb,
    FetcherFn,
    FuenteBloqueadaError,
    FuenteError,
    buscar_candidatos_wikipedia,
    obtener_url_publica,
)


@dataclass
class ReporteColumna:
    """Métricas de cobertura y verificación por columna externa agregada."""

    nombre_columna: str
    fuente: str
    cobertura: float
    verificados: int
    total_filas: int
    rechazados_homonimo: int = 0
    rechazados_sin_evidencia: int = 0
    no_encontrados: int = 0
    aceptada: bool = True
    motivo_rechazo: str = ""
    citas_muestra: list[dict[str, str]] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el reporte de columna a diccionario."""
        return asdict(self)


@dataclass
class ResultadoEnriquecimiento:
    """Resultado completo del cruce web con trazabilidad de caché y citas."""

    df_enriquecido: pd.DataFrame
    columnas_agregadas: list[ReporteColumna] = field(default_factory=list)
    columnas_rechazadas: list[ReporteColumna] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    peticiones_red: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resumen de enriquecimiento a diccionario."""
        return {
            "filas": int(len(self.df_enriquecido)),
            "columnas_totales": int(self.df_enriquecido.shape[1]),
            "columnas_agregadas": [c.to_dict() for c in self.columnas_agregadas],
            "columnas_rechazadas": [c.to_dict() for c in self.columnas_rechazadas],
            "avisos": list(self.avisos),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "peticiones_red": self.peticiones_red,
        }


def diagnosticar_enriquecimiento(
    df: pd.DataFrame,
    target: str | None = None,
    pregunta: str = "",
    exclude: Sequence[str] | None = None,
) -> PlanEnriquecimiento:
    """Evalúa localmente si el dataset requiere variables externas para entrenar o responder ``pregunta``."""
    return evaluar_suficiencia(df, target=target, pregunta=pregunta, exclude=exclude)


def _elegir_columna_tabla(tabla: pd.DataFrame, propuesta: PropuestaVariable) -> str | None:
    objetivos = set(tokens_significativos(propuesta.nombre_columna.removeprefix("ext_")))
    objetivos.update(tokens_significativos(" ".join(propuesta.palabras_clave_busqueda)))
    objetivos.update(tokens_significativos(propuesta.descripcion))
    mejor_col: str | None = None
    mejor_score = 0
    for col in tabla.columns:
        c_toks = set(tokens_significativos(col))
        overlap = len(c_toks & objetivos)
        if overlap > mejor_score:
            mejor_score = overlap
            mejor_col = str(col)
    return mejor_col if mejor_score >= 1 else None


def _buscar_tabla_emparejable(
    doc: DocumentoWeb,
    entidades_norm: set[str],
) -> tuple[pd.DataFrame, str] | None:
    mejor: tuple[pd.DataFrame, str, int] | None = None
    for tbl in doc.tablas:
        if tbl.empty:
            continue
        for col in tbl.columns:
            vals_norm = {norm_texto(v) for v in tbl[col].dropna().tolist() if norm_texto(v)}
            matches = len(entidades_norm & vals_norm)
            if matches >= max(2, int(0.4 * max(1, len(entidades_norm)))):
                if mejor is None or matches > mejor[2]:
                    mejor = (tbl, str(col), matches)
    return (mejor[0], mejor[1]) if mejor else None


def _construir_serie(
    df: pd.DataFrame,
    llave: str,
    valores_por_entidad: dict[str, Any],
    tipo_dato: str,
) -> pd.Series:
    mapped = [valores_por_entidad.get(norm_texto(v)) if pd.notna(v) else np.nan for v in df[llave]]
    if tipo_dato == "numerica":
        return pd.to_numeric(pd.Series(mapped, index=df.index), errors="coerce")
    cleaned = [v if (v is not None and not (isinstance(v, float) and np.isnan(v))) else np.nan for v in mapped]
    return pd.Series(cleaned, index=df.index, dtype="object")


def _procesar_por_wikipedia(
    df: pd.DataFrame,
    prop: PropuestaVariable,
    *,
    idioma: str,
    max_entidades: int,
    cache: CacheDisco,
    fetcher: FetcherFn,
    wiki_memo: dict[tuple[str, str], list[DocumentoWeb]],
    avisos_globales: list[str],
) -> tuple[pd.Series, ReporteColumna]:
    llave = prop.columna_llave
    if not llave or llave not in df.columns:
        vacia = pd.Series([np.nan] * len(df), index=df.index)
        return vacia, ReporteColumna(
            nombre_columna=prop.nombre_columna,
            fuente="wikipedia",
            cobertura=0.0,
            verificados=0,
            total_filas=len(df),
            aceptada=False,
            motivo_rechazo="sin_columna_llave_en_dataset",
        )

    unicas_raw = [str(x).strip() for x in df[llave].dropna().astype(str).tolist() if str(x).strip()]
    entidades_unicas: list[str] = []
    vistas: set[str] = set()
    for ent in unicas_raw:
        k = norm_texto(ent)
        if k and k not in vistas:
            vistas.add(k)
            entidades_unicas.append(ent)

    if len(entidades_unicas) > max_entidades:
        aviso = (
            f"Se limitó la búsqueda de «{prop.nombre_columna}» a {max_entidades} de "
            f"{len(entidades_unicas)} entidades únicas; el resto quedó como NaN."
        )
        if aviso not in avisos_globales:
            avisos_globales.append(aviso)
        entidades_unicas = entidades_unicas[:max_entidades]

    valores_entidad: dict[str, Any] = {}
    citas: list[dict[str, str]] = []
    rech_hom = rech_evid = no_enc = 0

    for ent in entidades_unicas:
        k_ent = norm_texto(ent)
        memo_key = (k_ent, prop.tipo_entidad)
        if memo_key not in wiki_memo:
            try:
                wiki_memo[memo_key] = buscar_candidatos_wikipedia(
                    ent, prop.tipo_entidad, idioma=idioma, limite=3, cache=cache, fetcher=fetcher
                )
            except FuenteBloqueadaError as exc:
                wiki_memo[memo_key] = []
                avisos_globales.append(str(exc))
            except FuenteError as exc:
                wiki_memo[memo_key] = []
                avisos_globales.append(str(exc))

        candidatos = wiki_memo[memo_key]
        elegido: tuple[DocumentoWeb, float] | None = None
        for doc in candidatos:
            verif = verificar_documento_relevante(doc, ent, prop)
            if verif.corresponde:
                if elegido is None or verif.confianza > elegido[1]:
                    elegido = (doc, verif.confianza)
        if elegido is None:
            rech_hom += 1
            valores_entidad[k_ent] = np.nan
            continue

        ext = extraer_valor_verificado(elegido[0], ent, prop)
        if ext.estado == "verificado" and ext.valor is not None:
            valores_entidad[k_ent] = ext.valor
            if len(citas) < 5:
                citas.append({"entidad": ent, "valor": str(ext.valor), "cita": ext.cita, "url": ext.url})
        else:
            valores_entidad[k_ent] = np.nan
            if ext.estado == "rechazado_sin_evidencia":
                rech_evid += 1
            else:
                no_enc += 1

    serie = _construir_serie(df, llave, valores_entidad, prop.tipo_dato)
    reporte = ReporteColumna(
        nombre_columna=prop.nombre_columna,
        fuente=f"wikipedia:{idioma}",
        cobertura=0.0,
        verificados=0,
        total_filas=len(df),
        rechazados_homonimo=rech_hom,
        rechazados_sin_evidencia=rech_evid,
        no_encontrados=no_enc,
        citas_muestra=citas,
    )
    return serie, reporte


def _procesar_por_url_publica(
    df: pd.DataFrame,
    prop: PropuestaVariable,
    doc: DocumentoWeb,
) -> tuple[pd.Series, ReporteColumna]:
    llave = prop.columna_llave
    if not llave or llave not in df.columns:
        vacia = pd.Series([np.nan] * len(df), index=df.index)
        return vacia, ReporteColumna(
            nombre_columna=prop.nombre_columna,
            fuente=doc.url,
            cobertura=0.0,
            verificados=0,
            total_filas=len(df),
            aceptada=False,
            motivo_rechazo="sin_columna_llave_en_dataset",
        )

    entidades_unicas = [str(x).strip() for x in df[llave].dropna().astype(str).unique() if str(x).strip()]
    entidades_norm = {norm_texto(e) for e in entidades_unicas if norm_texto(e)}
    valores_entidad: dict[str, Any] = {}
    citas: list[dict[str, str]] = []
    rech_hom = rech_evid = no_enc = 0

    emparejada = _buscar_tabla_emparejable(doc, entidades_norm)
    if emparejada is not None:
        tbl, col_llave_tbl = emparejada
        col_val_tbl = _elegir_columna_tabla(tbl, prop)
        if col_val_tbl is None:
            vacia = pd.Series([np.nan] * len(df), index=df.index)
            return vacia, ReporteColumna(
                nombre_columna=prop.nombre_columna,
                fuente=doc.url,
                cobertura=0.0,
                verificados=0,
                total_filas=len(df),
                aceptada=False,
                motivo_rechazo=f"ninguna_columna_de_la_tabla_corresponde_a_{prop.nombre_columna}",
            )
        for _, row in tbl.iterrows():
            k = norm_texto(row[col_llave_tbl])
            raw_v = row[col_val_tbl]
            if not k or pd.isna(raw_v):
                continue
            val = _parse_numero(raw_v) if prop.tipo_dato == "numerica" else _limpiar_categorica(str(raw_v))
            if val is not None:
                valores_entidad[k] = val
                if len(citas) < 5:
                    citas.append(
                        {
                            "entidad": str(row[col_llave_tbl]),
                            "valor": str(val),
                            "cita": f"Tabla ({col_val_tbl}={raw_v})",
                            "url": doc.url,
                        }
                    )
    else:
        for ent in entidades_unicas:
            k = norm_texto(ent)
            verif = verificar_documento_relevante(doc, ent, prop)
            if not verif.corresponde:
                rech_hom += 1
                valores_entidad[k] = np.nan
                continue
            ext = extraer_valor_verificado(doc, ent, prop)
            if ext.estado == "verificado" and ext.valor is not None:
                valores_entidad[k] = ext.valor
                if len(citas) < 5:
                    citas.append({"entidad": ent, "valor": str(ext.valor), "cita": ext.cita, "url": doc.url})
            elif ext.estado == "rechazado_sin_evidencia":
                rech_evid += 1
                valores_entidad[k] = np.nan
            else:
                no_enc += 1
                valores_entidad[k] = np.nan

    serie = _construir_serie(df, llave, valores_entidad, prop.tipo_dato)
    return serie, ReporteColumna(
        nombre_columna=prop.nombre_columna,
        fuente=doc.url,
        cobertura=0.0,
        verificados=0,
        total_filas=len(df),
        rechazados_homonimo=rech_hom,
        rechazados_sin_evidencia=rech_evid,
        no_encontrados=no_enc,
        citas_muestra=citas,
    )


def ejecutar_enriquecimiento(
    df: pd.DataFrame,
    propuestas: Sequence[PropuestaVariable],
    *,
    fuente: str = "wikipedia",
    url_publica: str | None = None,
    target: str | None = None,
    max_entidades: int = 25,
    idioma: str = "es",
    cache_dir: Path | str | None = None,
    fetcher: FetcherFn | None = None,
    min_cobertura: float = 0.40,
) -> ResultadoEnriquecimiento:
    """Obtiene, verifica y fusiona variables externas solo si pasan todas las compuertas de calidad."""
    if not propuestas:
        return ResultadoEnriquecimiento(
            df_enriquecido=df.copy(),
            avisos=["No se seleccionaron variables para enriquecer."],
        )

    cache = CacheDisco(cache_dir=cache_dir)
    red_calls = [0]
    base_fetcher = fetcher or fuentes._default_fetcher

    def tracked_fetcher(url: str, timeout: float) -> tuple[int, str, str]:
        red_calls[0] += 1
        return base_fetcher(url, timeout)

    df_out = df.copy()
    agregadas: list[ReporteColumna] = []
    rechazadas: list[ReporteColumna] = []
    avisos: list[str] = []
    wiki_memo: dict[tuple[str, str], list[DocumentoWeb]] = {}

    doc_publico: DocumentoWeb | None = None
    if fuente == "url_publica":
        if not url_publica or not url_publica.strip():
            raise ValueError("Debes indicar una URL pública cuando el origen es 'url_publica'.")
        doc_publico = obtener_url_publica(url_publica, cache=cache, fetcher=tracked_fetcher)
    elif fuente != "wikipedia":
        raise ValueError(f"Fuente desconocida: '{fuente}' (usa 'wikipedia' o 'url_publica').")

    for prop in propuestas:
        if prop.nombre_columna in df_out.columns:
            avisos.append(f"Se omitió '{prop.nombre_columna}' porque ya existe en el dataset.")
            continue
        if doc_publico is not None:
            serie, rep = _procesar_por_url_publica(df_out, prop, doc_publico)
        else:
            serie, rep = _procesar_por_wikipedia(
                df_out,
                prop,
                idioma=idioma,
                max_entidades=int(max_entidades),
                cache=cache,
                fetcher=tracked_fetcher,
                wiki_memo=wiki_memo,
                avisos_globales=avisos,
            )

        cal = evaluar_calidad_columna(serie, prop, df, target=target, min_cobertura=min_cobertura)
        rep.cobertura = float(cal["cobertura"])
        rep.verificados = int(cal["verificados"])
        rep.aceptada = bool(cal["aceptada"])
        rep.motivo_rechazo = str(cal["motivo_rechazo"])
        rep.avisos = list(cal["avisos"])

        if rep.aceptada:
            df_out[prop.nombre_columna] = serie
            agregadas.append(rep)
            avisos.extend(rep.avisos)
        else:
            rechazadas.append(rep)

    return ResultadoEnriquecimiento(
        df_enriquecido=df_out,
        columnas_agregadas=agregadas,
        columnas_rechazadas=rechazadas,
        avisos=list(dict.fromkeys(avisos)),
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        peticiones_red=red_calls[0],
    )


def guardar_resultado(
    resultado: ResultadoEnriquecimiento,
    out_csv: Path | str,
    out_report: Path | str | None = None,
) -> tuple[Path, Path | None]:
    """Guarda el CSV enriquecido y opcionalmente el reporte de procedencia y citas."""
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    resultado.df_enriquecido.to_csv(csv_path, index=False, encoding="utf-8")
    rep_path: Path | None = None
    if out_report is not None:
        rep_path = Path(out_report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(resultado.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, rep_path
