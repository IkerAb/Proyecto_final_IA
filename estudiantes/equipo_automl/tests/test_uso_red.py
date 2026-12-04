"""Paquete del modelo y motor de predicción (rama usoRed, fase A)."""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import data_manager as dm
import trainer_engine as engine
from uso_red import Predictor, exportar
from uso_red.paquete import NOMBRE_FICHA, NOMBRE_MODELO


def _entrenar(bundle, **kwargs):
    config = engine.TrainConfig(
        checkpoint_path=Path(tempfile.mkdtemp()) / "best.pt", device="cpu", seed=0, **kwargs
    )
    return engine.train(bundle, config)


def _sin_objetivo(bundle) -> pd.DataFrame:
    return bundle.raw_test.drop(columns=[bundle.target])


@pytest.fixture(scope="module")
def iris():
    bundle = dm.load_builtin("Iris", seed=0)
    result = _entrenar(bundle, learning_rate=1e-2, batch_size=16, epochs=40, hidden_layers=(16,), dropout=0.0, patience=40)
    paquete = exportar(bundle, result.checkpoint_path, Path(tempfile.mkdtemp()))
    return bundle, result, paquete


@pytest.fixture(scope="module")
def vino():
    bundle = dm.load_builtin("Wine Quality (tinto)", seed=0)
    result = _entrenar(bundle, learning_rate=1e-3, batch_size=64, epochs=8, hidden_layers=(32,), dropout=0.0, patience=8)
    paquete = exportar(bundle, result.checkpoint_path, Path(tempfile.mkdtemp()) / "vino.zip")
    return bundle, result, paquete


@pytest.fixture(scope="module")
def clientes():
    """Tabular con numéricas, una categoría y una fecha, para probar los avisos de cada tipo."""
    rng = np.random.default_rng(0)
    n = 300
    edad = rng.integers(18, 71, n)
    plan = rng.choice(["basico", "plus", "premium"], n)
    alta = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1460, n), unit="D")
    ingreso = rng.normal(20_000, 5_000, n).round(2)
    baja = np.where((plan == "basico") & (edad < 40), "si", "no")
    df = pd.DataFrame(
        {"edad": edad, "plan": plan, "alta": alta.strftime("%Y-%m-%d"), "ingreso": ingreso, "baja": baja}
    )
    bundle = dm.prepare_tabular(df, "baja", task="classification", seed=0)
    result = _entrenar(bundle, learning_rate=1e-2, batch_size=32, epochs=15, hidden_layers=(16,), dropout=0.0, patience=15)
    paquete = exportar(bundle, result.checkpoint_path, Path(tempfile.mkdtemp()), nombre="Clientes")
    return bundle, result, paquete


# ---------------------------------------------------------------------------
# Paquete y ficha
# ---------------------------------------------------------------------------


def test_paquete_trae_modelo_y_ficha(iris):
    bundle, _, paquete = iris
    with zipfile.ZipFile(paquete) as zf:
        assert set(zf.namelist()) == {NOMBRE_MODELO, NOMBRE_FICHA}
        ficha = json.loads(zf.read(NOMBRE_FICHA))
    assert ficha["tarea"] == "classification" and ficha["objetivo"] == "species"
    assert ficha["clases"] == bundle.class_names
    assert [e["nombre"] for e in ficha["entradas"]] == bundle.preprocessor.raw_input_columns
    for e in ficha["entradas"]:
        assert e["tipo"] == "numerica" and e["min"] <= e["p05"] <= e["mediana"] <= e["p95"] <= e["max"]
    m = ficha["metricas_test"]
    assert m["principal"][0] == "accuracy" and m["n_test"] == len(bundle.y_test)
    assert sum(c["predichos"] for c in m["por_clase"].values()) == len(bundle.y_test)
    assert ficha["entrenamiento"]["mejor_epoca"] >= 1


def test_rangos_salen_de_train_en_unidades_originales(iris):
    bundle, _, _ = iris
    ficha = Predictor.desde_sesion(bundle, iris[1].model).ficha
    df = dm.read_csv(dm.BUILTIN_DATASETS["Iris"]["path"])
    train = df.drop_duplicates().iloc[bundle.split.train]
    petalo = next(e for e in ficha["entradas"] if e["nombre"] == "petal_length")
    assert petalo["min"] == pytest.approx(train["petal_length"].min(), abs=1e-3)
    assert petalo["max"] == pytest.approx(train["petal_length"].max(), abs=1e-3)


def test_exportar_rechaza_checkpoint_de_otros_datos(iris, vino):
    _, iris_result, _ = iris
    vino_bundle, _, _ = vino
    with pytest.raises(ValueError, match="no corresponde"):
        exportar(vino_bundle, iris_result.checkpoint_path, Path(tempfile.mkdtemp()))


def test_zip_sin_ficha_y_pickle_peligroso_se_rechazan(tmp_path):
    raro = tmp_path / "raro.zip"
    with zipfile.ZipFile(raro, "w") as zf:
        zf.writestr("otra_cosa.txt", "hola")
    with pytest.raises(ValueError, match="paquete de modelo"):
        Predictor.desde_paquete(raro)

    peligroso = tmp_path / "peligroso.pt"
    torch.save({"model_state": {}, "preprocessor": {}, "trampa": Path("/tmp")}, peligroso)
    with pytest.raises(ValueError, match="por seguridad"):
        Predictor.desde_paquete(peligroso)


def test_pt_suelto_funciona_sin_metricas(iris):
    bundle, result, _ = iris
    p = Predictor.desde_paquete(result.checkpoint_path)
    assert p.ficha["objetivo"] is None and p.ficha["metricas_test"] is None
    assert [a.tipo for a in p.avisos_modelo()] == ["sin_metricas"]
    r = p.predecir(_sin_objetivo(bundle).iloc[0].to_dict())
    assert r.clase in bundle.class_names and r.precision_test is None


# ---------------------------------------------------------------------------
# Predicción: mismos números que el motor
# ---------------------------------------------------------------------------


def test_iris_paquete_reproduce_al_motor(iris):
    bundle, result, paquete = iris
    p = Predictor.desde_paquete(paquete)
    preds = p.predecir_lote(_sin_objetivo(bundle))
    esperado = engine.predict(result.model, bundle.X_test, "classification")
    obtenido = np.array([[r.probabilidades[c] for c in bundle.class_names] for r in preds])
    np.testing.assert_allclose(obtenido, esperado, atol=1e-4)
    # Test puede traer valores fuera del rango de Train: el aviso es correcto, no un error.
    assert {a.tipo for r in preds for a in r.avisos} <= {"poca_confianza", "fuera_de_rango"}

    sesion = Predictor.desde_sesion(bundle, result.model).predecir(_sin_objetivo(bundle).iloc[0].to_dict())
    assert sesion.probabilidades == preds[0].probabilidades


def test_vino_regresion_en_unidades_originales(vino):
    bundle, result, paquete = vino
    p = Predictor.desde_paquete(paquete)
    preds = p.predecir_lote(_sin_objetivo(bundle))
    esperado = bundle.inverse_target(engine.predict(result.model, bundle.X_test, "regression")).ravel()
    np.testing.assert_allclose([r.valor for r in preds], esperado, rtol=1e-4, atol=1e-4)
    r = preds[0]
    assert r.rango is not None and r.rango[0] < r.valor < r.rango[1]
    assert p.ficha["error_tipico"]["p80"] > 0
    assert "quality" in r.resumen() and "Rango probable" in r.resumen()


def test_tabla_lote_agrega_columnas(vino):
    bundle, _, paquete = vino
    p = Predictor.desde_paquete(paquete)
    df = bundle.raw_test.head(5)
    tabla = p.tabla_lote(df)
    assert list(tabla.columns[: len(df.columns)]) == list(df.columns)
    assert {"prediccion", "rango_min", "rango_max", "avisos"} <= set(tabla.columns)
    assert (tabla["rango_min"] < tabla["prediccion"]).all()


def test_clientes_con_categoria_y_fecha_reproduce_al_motor(clientes):
    bundle, result, paquete = clientes
    p = Predictor.desde_paquete(paquete)
    tipos = {e["nombre"]: e["tipo"] for e in p.esquema()["entradas"]}
    assert tipos == {"edad": "numerica", "plan": "categoria", "alta": "fecha", "ingreso": "numerica"}
    edad = next(e for e in p.esquema()["entradas"] if e["nombre"] == "edad")
    assert edad["entero"] is True and isinstance(edad["min"], int)
    preds = p.predecir_lote(_sin_objetivo(bundle))
    esperado = engine.predict(result.model, bundle.X_test, "classification")
    obtenido = np.array([[r.probabilidades[c] for c in bundle.class_names] for r in preds])
    np.testing.assert_allclose(obtenido, esperado, atol=1e-4)


# ---------------------------------------------------------------------------
# Avisos
# ---------------------------------------------------------------------------


def _tipos(r):
    return {(a.tipo, a.columna) for a in r.avisos}


def test_avisos_de_valores_tabulares(iris):
    p = Predictor.desde_paquete(iris[2])
    r = p.predecir({
        "Sepal Length": "5,1",          # nombre y coma decimal tolerados
        "sepal_width": "mucho",          # no numérico
        "petal_length": 50,              # fuera de rango
        "species": "setosa",             # el objetivo se ignora sin aviso
        "color": "rojo",                 # columna desconocida
    })                                   # falta petal_width
    assert _tipos(r) >= {
        ("no_numerico", "sepal_width"),
        ("fuera_de_rango", "petal_length"),
        ("faltante", "petal_width"),
        ("columna_desconocida", "color"),
    }
    assert not any(a.columna in ("sepal_length", "species") for a in r.avisos)
    assert r.entrada["sepal_length"] == pytest.approx(5.1)
    relleno = next(e["relleno"] for e in p.esquema()["entradas"] if e["nombre"] == "petal_width")
    assert r.entrada["petal_width"] == relleno and r.entrada["petal_length"] == 50


def test_avisos_de_categoria_y_fecha(clientes):
    p = Predictor.desde_paquete(clientes[2])
    base = {"edad": 30, "plan": "PLUS", "alta": "2021-05-03", "ingreso": 20000}
    r = p.predecir(base)
    assert not r.avisos or r.avisos[0].tipo == "poca_confianza"
    assert r.entrada["plan"] == "plus"                       # mayúsculas toleradas

    r = p.predecir({**base, "plan": "oro", "alta": "ayer"})
    assert _tipos(r) >= {("categoria_nueva", "plan"), ("fecha_invalida", "alta")}
    plan = next(e for e in p.esquema()["entradas"] if e["nombre"] == "plan")
    assert r.entrada["plan"] == plan["relleno"]

    r = p.predecir({**base, "alta": "2031-01-01"})
    assert ("fuera_de_rango", "alta") in _tipos(r)


def test_poca_confianza_y_precision_de_test(iris):
    p = Predictor.desde_paquete(iris[2])
    r = p._armar(np.array([0.45, 0.40, 0.15]), [], {})
    assert r.confianza == "baja" and r.avisos[0].tipo == "poca_confianza"
    assert list(r.probabilidades) == [p.clases[0], p.clases[1], p.clases[2]]
    info = p.ficha["metricas_test"]["por_clase"][r.clase]
    assert r.precision_test == (info["precision"] if info["predichos"] else None)
    assert "Predicción" in r.resumen()


def test_ejemplo_es_una_fila_valida(clientes):
    p = Predictor.desde_paquete(clientes[2])
    r = p.predecir(p.ejemplo())
    assert all(a.tipo == "poca_confianza" for a in r.avisos)


# ---------------------------------------------------------------------------
# Imágenes
# ---------------------------------------------------------------------------


def test_mnist_imagen_por_ruta_y_por_pil():
    bundle = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    result = _entrenar(bundle, learning_rate=1e-3, batch_size=64, epochs=1, hidden_layers=(16,), dropout=0.0, patience=1)
    paquete = exportar(bundle, result.checkpoint_path, Path(tempfile.mkdtemp()))
    p = Predictor.desde_paquete(paquete)
    assert p.tipo == "image" and p.esquema()["imagen"]["tamano"] == bundle.preprocessor.image_size

    esperado = engine.predict(result.model, bundle.X_test[:1], "classification")[0]
    por_ruta = p.predecir_imagen(bundle.raw_test[0])
    with Image.open(bundle.raw_test[0]) as img:
        por_pil = p.predecir_imagen(img.copy())
    for r in (por_ruta, por_pil):
        np.testing.assert_allclose([r.probabilidades[c] for c in bundle.class_names], esperado, atol=1e-4)

    with pytest.raises(ValueError, match="imágenes"):
        p.predecir({"x": 1})
    with pytest.raises(ValueError, match="tabular"):
        Predictor.desde_paquete(exportar(*_iris_rapido())).predecir_imagen(bundle.raw_test[0])


def _iris_rapido():
    bundle = dm.load_builtin("Iris", seed=0)
    result = _entrenar(bundle, epochs=1, hidden_layers=(4,), dropout=0.0, patience=1)
    return bundle, result.checkpoint_path, Path(tempfile.mkdtemp())


# ---------------------------------------------------------------------------
# ¿Qué pasaría si…? (fase C)
# ---------------------------------------------------------------------------


def test_que_pasaria_si_coincide_con_dos_predicciones(iris):
    p = Predictor.desde_paquete(iris[2])
    fila = p.ejemplo()
    c = p.que_pasaria_si({**fila, "Sepal Length": fila.pop("sepal_length")}, "Petal Length", 6.5)
    assert c.columna == "petal_length" and c.valor_despues == 6.5
    base = {**fila, "sepal_length": c.antes.entrada["sepal_length"]}
    assert c.antes.probabilidades == p.predecir(base).probabilidades
    assert c.despues.probabilidades == p.predecir({**base, "petal_length": 6.5}).probabilidades
    esperado = "cambia" if c.antes.clase != c.despues.clase else "sigue siendo"
    assert esperado in c.resumen() and "«petal_length» pasa de" in c.resumen()
    with pytest.raises(ValueError, match="Puede cambiar: sepal_length"):
        p.que_pasaria_si(fila, "color", 1)


def test_que_pasaria_si_en_regresion_compara_con_el_error_tipico(vino):
    p = Predictor.desde_paquete(vino[2])
    fila = p.ejemplo()
    c = p.que_pasaria_si(fila, "alcohol", fila["alcohol"] + 0.01)
    assert c.cambio == pytest.approx(c.despues.valor - c.antes.valor)
    assert abs(c.cambio) < c.error_p80 and "error típico" in c.resumen()
    lejos = p.que_pasaria_si(fila, "alcohol", 99)
    assert ("fuera_de_rango", "alcohol") in _tipos(lejos.despues) and "fuera de lo visto" in lejos.resumen()


def test_barrido_numerico_recorre_el_rango_de_train(iris):
    p = Predictor.desde_paquete(iris[2])
    tabla = p.barrido(p.ejemplo(), "petal_length", puntos=10)
    e = next(x for x in p.esquema()["entradas"] if x["nombre"] == "petal_length")
    assert len(tabla) == 10 and tabla["valor"].iloc[0] == e["min"] and tabla["valor"].iloc[-1] == e["max"]
    assert tabla["actual"].sum() == 1
    np.testing.assert_allclose(tabla[p.clases].sum(axis=1), 1.0, atol=1e-3)
    assert (tabla["prediccion"] == tabla[p.clases].idxmax(axis=1)).all()
    assert "petal_length" in p.resumir_barrido(tabla, "petal_length")


def test_barrido_de_enteros_categorias_y_fechas(clientes):
    p = Predictor.desde_paquete(clientes[2])
    fila = {"edad": 30, "plan": "basico", "alta": "2021-05-03", "ingreso": 20000}
    edades = p.barrido(fila, "edad", puntos=200)["valor"]
    assert edades.tolist() == sorted(set(edades)) and all(isinstance(v, int) for v in edades)
    assert edades.iloc[0] == 18 and edades.iloc[-1] == 70
    planes = p.barrido(fila, "plan")
    assert planes["valor"].tolist() == ["basico", "plus", "premium"] and planes["actual"].tolist() == [True, False, False]
    assert "el modelo dice" in p.resumir_barrido(planes, "plan")
    anios = p.barrido(fila, "alta")
    assert anios["valor"].tolist() == [2020, 2021, 2022, 2023]
    assert anios.loc[anios["actual"], "valor"].tolist() == [2021]


def test_barrido_en_regresion_y_sin_rangos(vino, iris):
    p = Predictor.desde_paquete(vino[2])
    tabla = p.barrido(p.ejemplo(), "alcohol", puntos=8)
    assert (tabla["rango_min"] < tabla["prediccion"]).all() and (tabla["prediccion"] < tabla["rango_max"]).all()
    assert "la predicción va de" in p.resumir_barrido(tabla, "alcohol")
    suelto = Predictor.desde_paquete(iris[1].checkpoint_path)
    with pytest.raises(ValueError, match="rangos de Train"):
        suelto.barrido(suelto.ejemplo(), "petal_length")
