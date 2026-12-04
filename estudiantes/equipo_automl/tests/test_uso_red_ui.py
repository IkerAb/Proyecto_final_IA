"""Sección «Usar el modelo» (rama usoRed, fase B): lógica de la interfaz sin levantar el servidor."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

import data_manager as dm
import trainer_engine as engine
from uso_red import Predictor
from uso_red import ui


def _entrenar(bundle, **kwargs):
    config = engine.TrainConfig(checkpoint_path=Path(tempfile.mkdtemp()) / "best.pt", device="cpu", seed=0, **kwargs)
    return engine.train(bundle, config)


@pytest.fixture(scope="module")
def iris():
    bundle = dm.load_builtin("Iris", seed=0)
    bundle.report["dataset"] = "Iris"
    result = _entrenar(bundle, learning_rate=1e-2, batch_size=16, epochs=30, hidden_layers=(16,), dropout=0.0, patience=30)
    return bundle, result


@pytest.fixture(scope="module")
def vino():
    bundle = dm.load_builtin("Wine Quality (tinto)", seed=0)
    result = _entrenar(bundle, learning_rate=1e-3, batch_size=64, epochs=5, hidden_layers=(16,), dropout=0.0, patience=5)
    return bundle, result


def test_la_interfaz_se_construye_con_la_seccion_nueva(monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    demo = app.build_demo()
    textos = {v for b in demo.blocks.values() if isinstance(v := getattr(b, "value", None), str)}
    assert "Usar el modelo recién entrenado" in textos and "Predecir el archivo" in textos


def test_sin_modelo_los_botones_explican_que_falta():
    assert "Ningún modelo" in ui.describir(None)
    with pytest.raises(ValueError, match="entrena"):
        ui.usar_sesion(None, None)
    with pytest.raises(ValueError, match="entrena"):
        ui.exportar_sesion(None, None)
    with pytest.raises(ValueError, match="Carga un modelo"):
        ui.predecir_valores(None, {})
    with pytest.raises(ValueError, match="Carga un modelo"):
        ui.predecir_archivo(None, "x.csv")


def test_modelo_de_la_sesion_y_formulario(iris):
    bundle, result = iris
    p = ui.usar_sesion(bundle, result)
    texto = ui.describir(p)
    assert "Iris" in texto and "species" in texto and "acertó" in texto and "Pide 4 datos" in texto
    pred = ui.predecir_valores(p, p.ejemplo())
    assert pred.clase in bundle.class_names
    assert set(ui.probabilidades(pred)) == set(bundle.class_names)


def test_exportar_y_volver_a_abrir_da_lo_mismo(iris):
    bundle, result = iris
    zip_path = ui.exportar_sesion(bundle, result)
    assert zip_path.suffix == ".zip" and zip_path.name.startswith("modelo_iris_")
    sesion, abierto = ui.usar_sesion(bundle, result), Predictor.desde_paquete(zip_path)
    fila = bundle.raw_test.drop(columns=["species"]).iloc[3].to_dict()
    assert sesion.predecir(fila).probabilidades == abierto.predecir(fila).probabilidades
    assert ui.describir(abierto).startswith("**Modelo:** Iris")


def test_csv_clasificacion(iris, tmp_path):
    bundle, result = iris
    p = ui.usar_sesion(bundle, result)
    ruta = tmp_path / "flores.csv"
    bundle.raw_test.drop(columns=["species"]).to_csv(ruta, index=False)
    md, vista, salida = ui.predecir_archivo(p, ruta)
    assert f"{len(bundle.raw_test)} filas predichas" in md and "Resultado:" in md
    assert list(vista.columns[:4]) == ["prediccion", "probabilidad", "confianza", "avisos"]
    completo = pd.read_csv(salida)
    assert len(completo) == len(bundle.raw_test) and completo["prediccion"].isin(bundle.class_names).all()


def test_csv_regresion_con_columnas_faltantes(vino, tmp_path):
    bundle, result = vino
    p = ui.usar_sesion(bundle, result)
    ruta = tmp_path / "vinos.csv"
    bundle.raw_test.drop(columns=["quality", "density"]).head(20).to_csv(ruta, index=False)
    md, vista, _ = ui.predecir_archivo(p, ruta)
    assert "Predicción promedio" in md and "`density`" in md and "20 filas traen avisos" in md
    assert (vista["rango_min"] < vista["prediccion"]).all()


def test_csv_sin_columnas_del_modelo_o_con_modelo_de_imagenes(iris, tmp_path):
    bundle, result = iris
    p = ui.usar_sesion(bundle, result)
    ruta = tmp_path / "otra_cosa.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(ruta, index=False)
    with pytest.raises(ValueError, match="ninguna de las columnas"):
        ui.predecir_archivo(p, ruta)

    imagenes = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    r = _entrenar(imagenes, epochs=1, hidden_layers=(8,), dropout=0.0, patience=1)
    with pytest.raises(ValueError, match="imágenes"):
        ui.predecir_archivo(ui.usar_sesion(imagenes, r), ruta)
    assert "Pide una imagen" in ui.describir(ui.usar_sesion(imagenes, r))


# ---------------------------------------------------------------------------
# ¿Qué pasaría si…? (fase C)
# ---------------------------------------------------------------------------


def test_pista_y_comparar(iris):
    bundle, result = iris
    p = ui.usar_sesion(bundle, result)
    assert ui.pista(p, "petal_length").startswith("Un número (Train:") and ui.pista(None, "x") == ""
    texto = ui.comparar(p, p.ejemplo(), "petal_length", "6,5")
    assert "«petal_length» pasa de" in texto and ui.NOTA_CAUSA in texto
    with pytest.raises(ValueError, match="nuevo valor"):
        ui.comparar(p, p.ejemplo(), "petal_length", " ")
    with pytest.raises(ValueError, match="Elige"):
        ui.comparar(p, p.ejemplo(), None, 1)


def test_barrer_devuelve_datos_para_graficar(iris, vino):
    bundle, result = iris
    p = ui.usar_sesion(bundle, result)
    texto, datos, categorica = ui.barrer(p, p.ejemplo(), "petal_width")
    assert not categorica and list(datos.columns) == ["valor", "serie", "y"]
    assert set(datos["serie"]) == set(bundle.class_names) and "Tu fila tiene" in texto

    bundle, result = vino
    p = ui.usar_sesion(bundle, result)
    _, datos, _ = ui.barrer(p, p.ejemplo(), "alcohol")
    assert set(datos["serie"]) == {"predicción", "rango mínimo", "rango máximo"}
