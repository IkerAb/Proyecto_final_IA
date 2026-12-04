"""Preguntas a la red en lenguaje natural (fase D): Qwen simulado, red y Predictor reales."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_manager as dm
import trainer_engine as engine
from asistente import decision, preguntas_red as pr, preguntas_ui
from uso_red import Predictor


def _entrenar(bundle, **kwargs):
    config = engine.TrainConfig(checkpoint_path=Path(tempfile.mkdtemp()) / "best.pt", device="cpu", seed=0, **kwargs)
    return engine.train(bundle, config)


@pytest.fixture(scope="module")
def iris():
    bundle = dm.load_builtin("Iris", seed=0)
    result = _entrenar(bundle, learning_rate=1e-2, batch_size=16, epochs=30, hidden_layers=(16,), dropout=0.0, patience=30)
    return Predictor.desde_sesion(bundle, result.model)


@pytest.fixture(scope="module")
def clientes():
    rng = np.random.default_rng(0)
    n = 240
    edad = rng.integers(18, 71, n)
    plan = rng.choice(["basico", "plus", "premium"], n)
    df = pd.DataFrame({"edad": edad, "plan": plan, "baja": np.where((plan == "basico") & (edad < 40), "si", "no")})
    bundle = dm.prepare_tabular(df, "baja", task="classification", seed=0)
    result = _entrenar(bundle, learning_rate=1e-2, batch_size=32, epochs=10, hidden_layers=(8,), dropout=0.0, patience=10)
    return Predictor.desde_sesion(bundle, result.model)


def _sin_qwen(monkeypatch):
    monkeypatch.setattr(decision, "resolve_provider", lambda: "mock")


def _qwen(monkeypatch, salidas):
    """Respuestas sucesivas de Qwen: [interpretación, explicación, …]."""
    monkeypatch.setattr(decision, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(decision, "ollama_healthy", lambda: True)
    it = iter(salidas)
    llamadas = []

    def llamar(system, user, schema, max_tokens=0):
        llamadas.append({"system": system, "user": user, "schema": schema})
        out = next(it)
        if isinstance(out, Exception):
            raise out
        return out, "qwen-falso"

    monkeypatch.setattr(decision, "_llamar_ollama", llamar)
    return llamadas


# ---------------------------------------------------------------------------
# Sin Qwen: reglas
# ---------------------------------------------------------------------------


def test_reglas_sacan_numeros_y_rellenan_lo_demas(monkeypatch, iris):
    _sin_qwen(monkeypatch)
    r = pr.responder("sepal_length = 5,1 y petal length: 1.4", iris)
    assert r["intencion"] == "predecir" and r["llm"]["provider"] == "reglas"
    assert r["caso"] == {"sepal_length": 5.1, "petal_length": 1.4}
    assert "Predicción:" in r["respuesta"] and "Supuse con valores típicos de Train: sepal_width, petal_width" in r["respuesta"]


def test_reglas_recorrer_explicar_y_sin_datos(monkeypatch, iris):
    _sin_qwen(monkeypatch)
    r = pr.responder("¿cómo cambia según petal_width?", iris)
    assert r["intencion"] == "recorrer" and "petal_width" in r["respuesta"] and "caso típico" in r["respuesta"]
    assert pr.responder("¿qué tan confiable es?", iris)["intencion"] == "explicar_modelo"
    r = pr.responder("hola", iris)
    assert r["intencion"] == "otro" and "No encontré datos" in r["respuesta"]


def test_sin_modelo_o_con_modelo_de_imagenes():
    assert "carga un modelo" in pr.responder("hola", None)["respuesta"].lower()

    class Imagen:
        tipo = "image"

    assert "imágenes" in pr.responder("hola", Imagen())["respuesta"]


# ---------------------------------------------------------------------------
# Con Qwen (simulado)
# ---------------------------------------------------------------------------


def test_qwen_interpreta_y_explica(monkeypatch, iris):
    llamadas = _qwen(monkeypatch, [
        {"intencion": "predecir", "columna": None,
         "valores": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}},
        {"respuesta": "Es Iris-setosa y el modelo está muy seguro."},
    ])
    r = pr.responder("una flor con sépalo de 5.1 por 3.5 y pétalo de 1.4 por 0.2", iris)
    assert r["respuesta"].startswith("Es Iris-setosa") and r["llm"]["model"] == "qwen-falso"
    assert r["caso"]["petal_width"] == 0.2 and "Supuse" not in r["respuesta"]
    esquema = llamadas[0]["schema"]
    assert esquema["properties"]["intencion"]["enum"] == list(pr.INTENCIONES)
    assert esquema["properties"]["valores"]["properties"]["petal_length"]["type"] == ["number", "null"]


def test_qwen_no_puede_inventar_valores(monkeypatch, iris):
    _qwen(monkeypatch, [
        {"intencion": "predecir", "columna": None,
         "valores": {"petal_length": 4.0, "sepal_width": 3.0, "sepal_length": None, "petal_width": None}},
        {"respuesta": "Sale versicolor."},
    ])
    r = pr.responder("el pétalo mide 4 cm", iris)
    assert r["caso"] == {"petal_length": 4}  # sepal_width = 3 no está en el mensaje: se descarta
    assert r["llm"]["valores_descartados"] == ["sepal_width"]


def test_categoria_debe_salir_del_mensaje(monkeypatch, clientes):
    _qwen(monkeypatch, [
        {"intencion": "predecir", "columna": None, "valores": {"edad": 25, "plan": "basico"}},
        {"respuesta": "Es probable que se dé de baja."},
        {"intencion": "predecir", "columna": None, "valores": {"edad": 30, "plan": "premium"}},
        {"respuesta": "Probablemente se queda."},
    ])
    r = pr.responder("un cliente de 25 años con plan básico", clientes)
    assert r["caso"] == {"edad": 25, "plan": "basico"}
    r = pr.responder("y si tuviera 30 años?", clientes, r["caso"])
    assert r["caso"] == {"edad": 30, "plan": "basico"}  # «premium» no se dijo: se queda el plan anterior


def test_explicacion_con_numeros_inventados_usa_la_frase_fija(monkeypatch, iris):
    _qwen(monkeypatch, [
        {"intencion": "predecir", "columna": None, "valores": {"petal_length": 5, "petal_width": 1.8}},
        {"respuesta": "Es virginica con 73% de seguridad."},
    ])
    caso = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    r = pr.responder("¿y si el pétalo midiera 5 por 1.8?", iris, caso)
    assert r["respuesta"].startswith("Predicción:") and r["llm"]["explicacion_descartada"]
    assert "Antes del cambio decía:" in r["respuesta"]
    assert r["caso"]["petal_length"] == 5 and r["caso"]["sepal_length"] == 5.1


def test_si_qwen_falla_se_usan_las_reglas(monkeypatch, iris):
    _qwen(monkeypatch, [TimeoutError("lento"), TimeoutError("lento")])
    r = pr.responder("petal_length 6", iris)
    assert r["llm"]["provider"] == "reglas" and r["caso"] == {"petal_length": 6}
    assert r["respuesta"].startswith("Predicción:")


def test_qwen_recorrer(monkeypatch, iris):
    _qwen(monkeypatch, [{"intencion": "recorrer", "columna": "petal_length", "valores": {}}])
    r = pr.responder("¿cómo influye el largo del pétalo?", iris)
    assert r["intencion"] == "recorrer" and "«petal_length»" in r["respuesta"] and pr.NOTA_CAUSA in r["respuesta"]


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------


def test_la_conversacion_guarda_el_caso_y_se_reinicia_con_otro_modelo(monkeypatch, iris, clientes):
    _sin_qwen(monkeypatch)
    hist, caja, estado, caso_md = preguntas_ui.enviar("petal_length 5", [], None, iris)
    assert caja == "" and estado["caso"] == {"petal_length": 5.0} and "petal_length = 5" in caso_md
    hist, _, estado, _ = preguntas_ui.enviar("sepal_width 3", hist, estado, iris)
    assert estado["caso"] == {"petal_length": 5.0, "sepal_width": 3.0} and len(hist) == 4
    hist, _, estado, _ = preguntas_ui.enviar("edad 30", hist, estado, clientes)
    assert estado["caso"] == {"edad": 30} and "otro modelo" in hist[4]["content"]


def test_la_app_incluye_la_caja_de_preguntas(monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    demo = app.build_demo()
    textos = {v for b in demo.blocks.values() if isinstance(v := getattr(b, "value", None), str)}
    assert "Preguntar" in textos and "Empezar otro caso" in textos
