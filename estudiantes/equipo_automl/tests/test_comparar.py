"""Pruebas para layout de columnas, resumen Train + PDP en ficha.json y comparación de grupos."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

import data_manager as dm
import trainer_engine as engine
from asistente import decision, preguntas_red as pr
from uso_red import Predictor, paquete


def test_columnas_transformadas_mapea_exactamente_cada_columna():
    df = pd.DataFrame(
        {
            "num_a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "num_b": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "cat": ["rojo", "azul", "verde", "rojo", "azul", "verde"],
            "ord": ["bajo", "medio", "alto", "bajo", "medio", "alto"],
            "target": ["c0", "c1", "c0", "c1", "c0", "c1"],
        }
    )
    pre = dm.TabularPreprocessor(task="classification", ordinal_orders={"ord": ["bajo", "medio", "alto"]}).fit(
        df.drop(columns=["target"]), df["target"]
    )
    idx_map = paquete.columnas_transformadas(pre)
    assert set(idx_map) == {"num_a", "num_b", "cat", "ord"}

    base = {"num_a": 2.0, "num_b": 20.0, "cat": "rojo", "ord": "bajo"}
    alts = {"num_a": [5.0], "num_b": [50.0], "cat": ["azul", "verde"], "ord": ["alto"]}
    x_base = pre.transform(pd.DataFrame([base]))[0]
    for col, nuevos in alts.items():
        union_changed: set[int] = set()
        for nuevo in nuevos:
            mod = dict(base)
            mod[col] = nuevo
            x_mod = pre.transform(pd.DataFrame([mod]))[0]
            changed = [i for i in range(len(x_base)) if abs(float(x_base[i] - x_mod[i])) > 1e-6]
            assert changed and set(changed) <= set(idx_map[col])
            union_changed.update(changed)
        assert sorted(union_changed) == idx_map[col]


def test_exportar_resumen_train_pdp_y_preguntas_comparar(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n = 180
    generos = rng.choice(["Female", "Male"], size=n)
    edades = rng.integers(18, 60, size=n)
    pesos = np.where(generos == "Female", rng.normal(98, 8, n), rng.normal(72, 8, n))
    y = np.where((generos == "Female") | (pesos > 90), "Obesity_Type_I", "Normal_Weight")
    df = pd.DataFrame({"Gender": generos, "Age": edades, "Weight": pesos, "NObeyesdad": y})

    bundle = dm.prepare_tabular(df, "NObeyesdad", task="classification", seed=7)
    ckpt = tmp_path / "modelo.pt"
    res = engine.train(
        bundle,
        engine.TrainConfig(epochs=8, batch_size=32, hidden_layers=(16,), dropout=0.0, learning_rate=2e-2, checkpoint_path=ckpt),
    )
    zip_path = tmp_path / "modelo_obesidad.zip"
    paquete.exportar(bundle, ckpt, zip_path, model=res.model, engine=engine)

    pred = Predictor.desde_paquete(zip_path, engine=engine)
    assert isinstance(pred.ficha.get("resumen_train"), dict)
    assert isinstance(pred.ficha.get("efecto_modelo"), dict)
    assert "Gender" in pred.ficha["resumen_train"]["columnas"]
    assert "Gender" in pred.ficha["efecto_modelo"]["columnas"]

    monkeypatch.setattr(decision, "resolve_provider", lambda: "mock")
    r_gen = pr.responder("¿cuál es el género con más obesidad?", pred)
    assert r_gen["intencion"] == "comparar"
    assert "Female" in r_gen["respuesta"] and "Male" in r_gen["respuesta"] and "%" in r_gen["respuesta"]
    assert "En los datos de entrenamiento" in r_gen["respuesta"]
    assert "Lo que aprendió la red" in r_gen["respuesta"]

    r_sexo = pr.responder("¿qué sexo tiene más obesidad?", pred)
    assert r_sexo["intencion"] == "comparar" and "Female" in r_sexo["respuesta"]

    # Retrocompatibilidad: un .zip antiguo sin resumen_train ni efecto_modelo sigue respondiendo
    old_zip = tmp_path / "modelo_viejo.zip"
    with zipfile.ZipFile(zip_path) as z_in, zipfile.ZipFile(old_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
        ficha_old = json.loads(z_in.read("ficha.json").decode("utf-8"))
        ficha_old.pop("resumen_train", None)
        ficha_old.pop("efecto_modelo", None)
        z_out.writestr("modelo.pt", z_in.read("modelo.pt"))
        z_out.writestr("ficha.json", json.dumps(ficha_old, ensure_ascii=False))

    pred_old = Predictor.desde_paquete(old_zip, engine=engine)
    r_old = pr.responder("¿cuál es el género con más obesidad?", pred_old)
    assert r_old["intencion"] == "comparar"
    assert "este modelo se exportó antes de guardar el resumen de Train" in r_old["respuesta"]
    assert "Female" in r_old["respuesta"] and "Male" in r_old["respuesta"]
