"""Preguntas a la red en lenguaje natural (fase D): Qwen simulado, red y Predictor reales."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_manager as dm
import trainer_engine as engine
from asistente import decision, preguntas_red as pr, preguntas_ui, significados
from intake.llm_client import opciones_contexto
from uso_red import Predictor, paquete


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


def _interpreta(*datos, intencion="predecir"):
    return {"intencion": intencion, "columna": None,
            "datos": [{"cita": c, "columna": col, "valor": v} for c, col, v in datos]}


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
        _interpreta(("sépalo de 5.1", "sepal_length", 5.1), ("por 3.5", "sepal_width", 3.5),
                    ("pétalo de 1.4", "petal_length", 1.4), ("por 0.2", "petal_width", 0.2)),
        {"respuesta": "Es Iris-setosa y el modelo está muy seguro."},
    ])
    r = pr.responder("una flor con sépalo de 5.1 por 3.5 y pétalo de 1.4 por 0.2", iris)
    assert r["respuesta"].startswith("Es Iris-setosa") and r["llm"]["model"] == "qwen-falso"
    assert r["caso"]["petal_width"] == 0.2 and "Supuse" not in r["respuesta"]
    esquema = llamadas[0]["schema"]
    assert esquema["properties"]["intencion"]["enum"] == list(pr.INTENCIONES)
    assert "petal_length" in esquema["properties"]["datos"]["items"]["properties"]["columna"]["enum"]


def test_qwen_no_puede_inventar_valores(monkeypatch, iris):
    _qwen(monkeypatch, [
        _interpreta(("mide 4 cm", "petal_length", 4.0), ("el pétalo", "sepal_width", 3.0)),
        {"respuesta": "Sale versicolor."},
    ])
    r = pr.responder("el pétalo mide 4 cm", iris)
    assert r["caso"] == {"petal_length": 4}  # sepal_width = 3 no está en el mensaje: se descarta
    assert r["llm"]["valores_descartados"] == ["sepal_width"]


def test_categoria_debe_salir_del_mensaje(monkeypatch, clientes):
    _qwen(monkeypatch, [
        _interpreta(("25 años", "edad", 25), ("plan básico", "plan", "basico")),
        {"respuesta": "Es probable que se dé de baja."},
        _interpreta(("30 años", "edad", 30), ("plan premium", "plan", "premium")),
        {"respuesta": "Probablemente se queda."},
    ])
    r = pr.responder("un cliente de 25 años con plan básico", clientes)
    assert r["caso"] == {"edad": 25, "plan": "basico"}
    r = pr.responder("y si tuviera 30 años?", clientes, r["caso"])
    assert r["caso"] == {"edad": 30, "plan": "basico"}  # «premium» no se dijo: se queda el plan anterior


def test_explicacion_con_numeros_inventados_usa_la_frase_fija(monkeypatch, iris):
    _qwen(monkeypatch, [
        _interpreta(("midiera 5", "petal_length", 5), ("por 1.8", "petal_width", 1.8)),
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
    _qwen(monkeypatch, [{"intencion": "recorrer", "columna": "petal_length", "datos": []}])
    r = pr.responder("¿cómo influye el largo del pétalo?", iris)
    assert r["intencion"] == "recorrer" and "«petal_length»" in r["respuesta"] and pr.NOTA_CAUSA in r["respuesta"]


_ENTRADAS = [
    {"nombre": "Height", "tipo": "numerica", "min": 1.45, "max": 1.98},
    {"nombre": "Weight", "tipo": "numerica", "min": 39.0, "max": 173.0},
    {"nombre": "Age", "tipo": "numerica", "min": 14.0, "max": 61.0},
    {"nombre": "Gender", "tipo": "categoria", "categorias": ["Female", "Male"]},
    {"nombre": "SMOKE", "tipo": "categoria", "categorias": ["no", "yes"]},
]


@pytest.mark.parametrize("cita, columna, valor", [
    ("mujer", "Gender", "Female"),
    ("fumo", "SMOKE", "yes"),
    ("160 cm", "Height", 1.6),
    ("1 metro 70", "Height", 1.7),
    ("uno setenta", "Height", 1.7),
    ("ochenta kilos", "Weight", 80),
    ("ciento diez kilos", "Weight", 110),
    ("treinta y dos años", "Age", 32),
    ("veinticinco años", "Age", 25),
    ("200 libras", "Weight", 90.7),
])
def test_acepta_datos_dichos_con_otras_palabras(cita, columna, valor):
    ok, fuera = pr._aterrizar({columna: valor}, f"soy así: {cita}.", _ENTRADAS, {columna: cita})
    assert ok == {columna: valor} and not fuera


def test_las_claves_del_significado_respaldan_el_numero():
    entradas = [{"nombre": "verduras", "tipo": "numerica", "min": 1, "max": 3,
                 "descripcion": "frecuencia (1 nunca, 2 a veces, 3 siempre)"}]
    cita = {"verduras": "casi siempre como verduras"}
    assert pr._aterrizar({"verduras": 3}, cita["verduras"], entradas, cita)[0] == {"verduras": 3}
    assert pr._aterrizar({"verduras": 1}, cita["verduras"], entradas, cita)[1] == ["verduras"]


def test_libras_meses_y_ceros():
    entradas = [{"nombre": "Weight", "tipo": "numerica", "min": 39, "max": 173},
                {"nombre": "antiguedad_meses", "tipo": "numerica", "min": 0, "max": 72},
                {"nombre": "llamadas", "tipo": "numerica", "min": 0, "max": 10}]
    citas = {"Weight": "200 libras", "antiguedad_meses": "dos años", "llamadas": "nunca ha llamado"}
    mensaje = "peso 200 libras, cliente hace dos años, nunca ha llamado"
    ok, fuera = pr._aterrizar({"Weight": 200, "antiguedad_meses": 24, "llamadas": 0}, mensaje, entradas, citas)
    assert ok == {"Weight": 90.72, "antiguedad_meses": 24, "llamadas": 0} and not fuera


def test_el_contexto_crece_solo_si_el_pedido_no_cabe():
    assert opciones_contexto("s" * 1000, "u" * 2000, 400) == {}
    assert opciones_contexto("s" * 1000, "u" * 15000, 800) == {"num_ctx": 8192}
    assert opciones_contexto("s", "u" * 100_000, 800) == {"num_ctx": 16384}


@pytest.mark.parametrize("mensaje, cita, columna, valor", [
    ("no sé mi estatura", "no sé mi estatura", "Height", 1.75),  # inventado: la cita no tiene números
    ("no sé si soy hombre", "no sé si soy hombre", "Gender", "Male"),
    ("no fumo", "no", "SMOKE", "no"),  # un «no» suelto no respalda nada
    ("mido 160 cm", "no fumo", "SMOKE", "no"),  # la cita no está en el mensaje
    ("peso 80", "peso 80", "Weight", 0.8),  # 80 ya cabe en la columna: no hay conversión
    ("tengo 25 años", "25 años", "Age", 52),
    ("soy mujer", "mujer", "Gender", "Otro"),
])
def test_descarta_datos_sin_respaldo(mensaje, cita, columna, valor):
    ok, fuera = pr._aterrizar({columna: valor}, mensaje, _ENTRADAS, {columna: cita})
    assert not ok and fuera == [columna]


def test_muestra_lo_entendido_y_avisa_si_no_hay_datos_nuevos(monkeypatch, clientes):
    llamadas = _qwen(monkeypatch, [
        _interpreta(("veinticinco años", "edad", 25), ("el barato", "plan", "basico")),
        {"respuesta": "Es probable que se dé de baja."},
        _interpreta(),
    ])
    r = pr.responder("tiene veinticinco años y paga el barato", clientes)
    assert r["caso"] == {"edad": 25, "plan": "basico"}
    assert "«el barato» → plan = basico" in r["respuesta"]
    r = pr.responder("¿y si le llamamos?", clientes, r["caso"])
    assert r["respuesta"].startswith("No saqué ningún dato nuevo") and len(llamadas) == 3


# ---------------------------------------------------------------------------
# Significado de las columnas
# ---------------------------------------------------------------------------


def test_lee_lineas_de_documentacion_sin_llm(monkeypatch):
    _sin_qwen(monkeypatch)
    doc = "Variables:\n- CAEC: come entre comidas\n* calc = bebe alcohol\nx_1 (num) - visitas al mes\notra: nada"
    assert significados.desde_documentacion(doc, ["CAEC", "CALC", "x_1", "x_10"]) == {
        "CAEC": "come entre comidas", "CALC": "bebe alcohol", "x_1": "visitas al mes"}


def test_qwen_solo_describe_columnas_que_la_documentacion_menciona(monkeypatch):
    llamadas = _qwen(monkeypatch, [{"CAEC": "Come entre comidas"}])
    doc = "El campo CAEC registra si la persona picotea."
    assert significados.desde_documentacion(doc, ["CAEC", "SCC"]) == {"CAEC": "Come entre comidas"}
    assert list(llamadas[0]["schema"]["properties"]) == ["CAEC"]


def test_los_significados_viajan_en_el_zip_y_llegan_a_qwen(monkeypatch, tmp_path):
    bundle = dm.load_builtin("Iris", seed=0)
    result = _entrenar(bundle, epochs=1, hidden_layers=(4,))
    paquete.exportar(bundle, result.checkpoint_path, tmp_path / "subido.zip", model=result.model)
    p = Predictor.desde_paquete(tmp_path / "subido.zip")
    tabla = preguntas_ui.tabla_significados(p)
    tabla.loc[tabla["dato"] == "petal_length", "qué significa"] = "largo del pétalo en cm"
    ruta = significados.guardar(p, preguntas_ui._de_tabla(tabla), tmp_path / "biblioteca")
    assert ruta == tmp_path / "biblioteca" / "subido.zip"
    otra_vez = Predictor.desde_paquete(ruta)
    assert significados.actuales(otra_vez)["petal_length"] == "largo del pétalo en cm"
    llamadas = _qwen(monkeypatch, [_interpreta()])
    pr.responder("hola", otra_vez)
    assert '"significado": "largo del pétalo en cm"' in llamadas[0]["user"]


def test_modelo_de_la_sesion_guarda_solo_en_memoria(iris, tmp_path):
    p = Predictor(dict(iris.ficha, entradas=[dict(e) for e in iris.ficha["entradas"]]), iris.model, iris.preprocessor)
    assert significados.guardar(p, {"petal_width": "ancho"}, tmp_path) is None
    assert significados.actuales(p)["petal_width"] == "ancho" and not list(tmp_path.iterdir())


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
