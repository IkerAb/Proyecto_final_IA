"""Pruebas automáticas para mantener sincronizada la documentación del proyecto."""

from __future__ import annotations

from scripts import verificar_docs


def test_documentacion_viva_sin_errores():
    errores = verificar_docs.verificar_todo()
    assert errores == [], f"Se encontraron inconsistencias documentales: {errores}"
    con_doc, total, _ = verificar_docs.cobertura_docstrings()
    assert total > 0
    assert (con_doc / total) >= verificar_docs.MIN_DOCSTRING_COVERAGE
