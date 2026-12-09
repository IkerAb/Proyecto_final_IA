"""Capa opcional de enriquecimiento externo con verificación estricta de relevancia."""

from __future__ import annotations

from enriquecimiento.catalogos import (
    agregar_covariables_pais,
    buscar_datasets_web,
    buscar_worldbank,
    consulta_pide_pais,
    descargar_dataset_web,
    expandir_consulta_en,
    parse_arff,
)
from enriquecimiento.diagnostico import MIN_RELEVANCIA, PlanEnriquecimiento, PropuestaVariable
from enriquecimiento.fuentes import (
    FuenteBloqueadaError,
    FuenteError,
    buscar_tablas_web,
    validar_url_publica,
)
from enriquecimiento.pipeline import (
    ReporteColumna,
    ResultadoEnriquecimiento,
    diagnosticar_enriquecimiento,
    ejecutar_enriquecimiento,
    guardar_resultado,
)

__all__ = [
    "FuenteBloqueadaError",
    "FuenteError",
    "MIN_RELEVANCIA",
    "PlanEnriquecimiento",
    "PropuestaVariable",
    "ReporteColumna",
    "ResultadoEnriquecimiento",
    "agregar_covariables_pais",
    "buscar_datasets_web",
    "buscar_tablas_web",
    "buscar_worldbank",
    "consulta_pide_pais",
    "descargar_dataset_web",
    "diagnosticar_enriquecimiento",
    "ejecutar_enriquecimiento",
    "expandir_consulta_en",
    "guardar_resultado",
    "parse_arff",
    "validar_url_publica",
]
