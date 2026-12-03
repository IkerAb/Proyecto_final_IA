"""Asistente de datos (fase 1): perfil, hallazgos, validación del LLM y receta. Sin Ollama."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data_manager as dm
from asistente import decision
from asistente.acciones import Accion, Receta, aplicar_receta, validar
from asistente.decision import numeros_permitidos, numeros_verificados, revisar
from asistente.perfil import detectar_hallazgos, perfil_dataset


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")


@pytest.fixture
def df_sucio() -> pd.DataFrame:
    """Presión con 0 = 'no medido', escala bajo/medio/alto, ingreso con 30 % vacío y una fuga."""
    rng = np.random.default_rng(0)
    n = 300
    presion = rng.normal(72, 12, n).round()
    presion[:30] = 0
    y = (rng.random(n) < 0.4).astype(int)
    ingreso = rng.normal(5e4, 1e4, n)
    ingreso[rng.random(n) < 0.3] = np.nan
    return pd.DataFrame({
        "id_cliente": np.arange(n),
        "presion": presion,
        "hijos": rng.integers(0, 6, n),
        "nivel": rng.choice(["bajo", "medio", "alto"], n),
        "ingreso": ingreso,
        "estado_pago": np.where(y == 1, "pagado", "pendiente"),
        "y": y,
    })


def _tipos(hallazgos) -> dict[str, str]:
    return {h.id: h.clase for h in hallazgos}


# ------------------------------ perfil y hallazgos ------------------------------


def test_detecta_cada_problema_con_su_clase(df_sucio):
    tipos = _tipos(detectar_hallazgos(df_sucio, "y"))
    assert tipos["id:id_cliente"] == "info"
    assert tipos["centinela:presion"] == "negocio"
    assert tipos["orden:nivel"] == "negocio"
    assert tipos["nulos_medios:ingreso"] == "tecnico"
    assert tipos["fuga:estado_pago"] == "negocio"
    # Un conteo (0, 1, 2…) no es un código de "sin dato".
    assert "centinela:hijos" not in tipos


def test_fuga_siempre_se_pregunta(df_sucio):
    fuga = next(h for h in detectar_hallazgos(df_sucio, "y") if h.tipo == "fuga")
    assert fuga.opciones == ["preguntar"]


def test_datasets_limpios_no_generan_preguntas():
    hallazgos = detectar_hallazgos(dm.read_csv(dm.BUILTIN_DATASETS["Iris"]["path"]), "species")
    assert not [h for h in hallazgos if h.clase == "negocio"]


def test_escala_ordinal_en_car_evaluation():
    df = pd.DataFrame({"safety": ["low", "med", "high"] * 20, "class": ["a", "b"] * 30})
    orden = next(h for h in detectar_hallazgos(df, "class") if h.tipo == "orden")
    assert orden.datos["orden"] == ["low", "med", "high"]


def test_perfil_resume_sin_filas_crudas(df_sucio):
    perfil = perfil_dataset(df_sucio, "y")
    assert perfil["filas"] == 300 and perfil["objetivo"] == "y"
    assert perfil["tarea_sugerida"] == "classification"
    col = next(c for c in perfil["detalle_columnas"] if c["columna"] == "ingreso")
    assert 20 < col["pct_nulos"] < 40 and len(col["ejemplos"]) <= 3


# ------------------------------ validación de acciones ------------------------------


@pytest.mark.parametrize(
    "accion",
    [
        Accion("borrar_todo", {}, "x"),
        Accion("excluir_columnas", {"columnas": ["no_existe"]}, "x"),
        Accion("excluir_columnas", {"columnas": ["y"]}, "x"),  # nunca el objetivo
        Accion("orden_categorias", {"columna": "nivel", "orden": ["bajo", "alto"]}, "x"),  # falta "medio"
        Accion("marcar_como_nulo", {"columna": "presion", "valores": [12345]}, "x"),  # no aparece
        Accion("recortar_atipicos", {"bajo": 20, "alto": 99}, "x"),
    ],
)
def test_validar_rechaza_acciones_invalidas(df_sucio, accion):
    with pytest.raises(ValueError):
        validar(accion, df_sucio, "y")


def test_receta_se_traduce_a_prepare_tabular(df_sucio):
    receta = Receta([
        Accion("excluir_columnas", {"columnas": ["estado_pago"]}, "fuga:estado_pago"),
        Accion("marcar_como_nulo", {"columna": "presion", "valores": [0]}, "centinela:presion"),
        Accion("orden_categorias", {"columna": "nivel", "orden": ["bajo", "medio", "alto"]}, "orden:nivel"),
        Accion("recortar_atipicos", {"bajo": 1, "alto": 99}, "atipicos"),
        Accion("excluir_columnas", {"columnas": ["fantasma"]}, "x"),  # ya no valida: se ignora
    ])
    df, kwargs = aplicar_receta(df_sucio, receta, "y")
    assert kwargs == {
        "exclude_columns": ["estado_pago"],
        "ordinal_orders": {"nivel": ["bajo", "medio", "alto"]},
        "clip_outliers": (1.0, 99.0),
    }
    assert df["presion"].isna().sum() == 30 and df_sucio["presion"].isna().sum() == 0  # no muta el original
    bundle = dm.prepare_tabular(df, "y", **kwargs)
    pre = bundle.report["preprocesamiento"]
    assert pre["descartadas"]["estado_pago"] == "excluida por el usuario"
    assert "nivel" in pre["ordinales"] and pre["recorte_outliers"]["percentiles"] == [1.0, 99.0]
    assert pre["imputacion"]["presion"] > 50  # mediana sin los 0: el código ya no arrastra la media


def test_receta_ida_y_vuelta_json():
    receta = Receta([Accion("recortar_atipicos", {"bajo": 1.0, "alto": 99.0}, "atipicos", "porque sí")])
    assert Receta.from_dict(receta.to_dict()).to_dict() == receta.to_dict()


# ------------------------------ decisiones del LLM ------------------------------


def test_sin_llm_usa_reglas(df_sucio):
    rev = revisar(df_sucio, "y")
    assert rev["llm"]["provider"] == "reglas"
    preguntas = {q["id"] for q in rev["preguntas"]}
    assert {"centinela:presion", "orden:nivel", "fuga:estado_pago"} <= preguntas
    assert rev["decisiones"]["nulos_medios:ingreso"]["opcion"] == "imputar"
    assert any("identificador" in a for a in rev["automatico"])


def _fake_llm(monkeypatch, respuesta):
    monkeypatch.setattr(decision, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(decision, "ollama_healthy", lambda: True)
    monkeypatch.setattr(decision, "_llamar_ollama", lambda *a: (respuesta, "qwen-falso"))


def test_decisiones_del_llm_se_respetan_y_validan(monkeypatch, df_sucio):
    _fake_llm(monkeypatch, {
        "resumen": "Revisé 300 filas.",
        "decisiones": [
            {"hallazgo": "nulos_medios:ingreso", "opcion": "excluir", "explicacion": "Faltan demasiados datos."},
            {"hallazgo": "orden:nivel", "opcion": "ignorar", "explicacion": "No importa."},
            {"hallazgo": "fuga:estado_pago", "opcion": "ignorar", "explicacion": "No importa."},  # no permitido
            {"hallazgo": "inventado", "opcion": "excluir", "explicacion": "x"},  # no existe
        ],
    })
    rev = revisar(df_sucio, "y")
    assert rev["llm"]["provider"] == "ollama" and rev["llm"]["rechazadas"] == 2
    assert rev["resumen"] == "Revisé 300 filas."
    assert rev["propuestas"][0]["accion"] == {
        "op": "excluir_columnas", "args": {"columnas": ["ingreso"]}, "origen": "nulos_medios:ingreso",
        "motivo": "Faltan demasiados datos.",
    }
    # La fuga se pregunta aunque el LLM quiera ignorarla; lo ignorado queda como opcional.
    assert "fuga:estado_pago" in {q["id"] for q in rev["preguntas"]}
    assert [q["id"] for q in rev["preguntas_opcionales"]] == ["orden:nivel"]
    # Lo que el LLM no decidió (centinela) lo completan las reglas.
    assert rev["decisiones"]["centinela:presion"]["fuente"] == "reglas"


def test_textos_con_numeros_inventados_se_descartan(monkeypatch, df_sucio):
    _fake_llm(monkeypatch, {
        "resumen": "El archivo tiene 9876 filas.",  # falso: tiene 300
        "decisiones": [{"hallazgo": "nulos_medios:ingreso", "opcion": "imputar",
                        "explicacion": "Solo falta el 3,7 % de los datos."}],
    })
    rev = revisar(df_sucio, "y")
    assert "9876" not in rev["resumen"] and "300" in rev["resumen"]
    assert rev["decisiones"]["nulos_medios:ingreso"]["explicacion"].startswith("Conviene conservarla")
    assert rev["llm"]["textos_descartados"] == 2


def test_llm_que_falla_no_rompe_la_app(monkeypatch, df_sucio):
    monkeypatch.setattr(decision, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(decision, "ollama_healthy", lambda: True)

    def boom(*_):
        raise TimeoutError

    monkeypatch.setattr(decision, "_llamar_ollama", boom)
    rev = revisar(df_sucio, "y")
    assert rev["llm"]["provider"] == "reglas" and "TimeoutError" in rev["llm"]["motivo"]


def test_verificador_de_numeros():
    permitidos = numeros_permitidos({"filas": 1599, "pct": 0.325, "texto": "«G2» (13)"})
    assert numeros_verificados("Hay 1599 filas y el 32,5 % está vacío en G2 (13).", permitidos)
    assert numeros_verificados("Faltan dos columnas.", permitidos)
    assert not numeros_verificados("Hay 1600 filas.", permitidos)
