"""Capa opcional de enriquecimiento externo con verificación estricta de relevancia."""

from __future__ import annotations

from enriquecimiento.diagnostico import MIN_RELEVANCIA, PlanEnriquecimiento, PropuestaVariable
from enriquecimiento.fuentes import FuenteBloqueadaError, FuenteError, validar_url_publica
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
    "diagnosticar_enriquecimiento",
    "ejecutar_enriquecimiento",
    "guardar_resultado",
    "validar_url_publica",
]
