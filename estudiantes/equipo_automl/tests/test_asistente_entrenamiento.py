"""Asesor de configuración de entrenamiento (fase 3): entrada, validación, reglas y UI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app
import data_manager as dm
import trainer_engine as engine
from asistente import decision, entrenamiento as ent


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")


@pytest.fixture(scope="module")
def bundle_iris():
    return dm.load_builtin("Iris", seed=42)


@pytest.fixture(scope="module")
def bundle_wine():
    return dm.load_builtin("Wine Quality (tinto)", seed=42)


@pytest.fixture(scope="module")
def bundle_mnist():
    return dm.load_builtin("MNIST (2000 imágenes)", seed=42)


@pytest.fixture(scope="module")
def bundle_desbalanceado():
    rng = np.random.default_rng(7)
    n = 400
    y = np.array(["comun"] * 340 + ["rara"] * 60)
    rng.shuffle(y)
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(5, 2, n),
        "f3": rng.uniform(0, 10, n),
        "clase": y,
    })
    return dm.prepare_tabular(df, "clase", task="classification", seed=42)


def _fake_ollama(monkeypatch, respuesta):
    monkeypatch.setattr(decision, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(decision, "ollama_healthy", lambda: True)
    calls = []

    def llamar(system, user, schema, max_tokens=0):
        calls.append({"system": system, "user": user, "schema": schema})
        if isinstance(respuesta, Exception):
            raise respuesta
        return respuesta, "qwen-falso"

    monkeypatch.setattr(decision, "_llamar_ollama", llamar)
    return calls


# ---------------------------------------------------------------------------
# Entrada calculada con código (sin LLM)
# ---------------------------------------------------------------------------


def test_resumen_entrenamiento_tabular_e_imagenes(bundle_iris, bundle_wine, bundle_mnist, bundle_desbalanceado):
    e_iris = ent.resumen_entrenamiento(bundle_iris)
    assert e_iris["tipo_dato"] == "tabular"
    assert e_iris["tarea"] == "classification"
    assert e_iris["filas_train"] == bundle_iris.split.sizes()["train"]
    assert e_iris["num_caracteristicas"] == 4
    assert e_iris["desbalance"]["hay_desbalance"] is False
    assert set(e_iris["pesos_de_clase"]) == set(bundle_iris.class_names)

    e_wine = ent.resumen_entrenamiento(bundle_wine)
    assert e_wine["tipo_dato"] == "tabular"
    assert e_wine["tarea"] == "regression"
    assert e_wine["num_caracteristicas"] == 11
    assert e_wine["desbalance"] is None and e_wine["pesos_de_clase"] is None

    e_img = ent.resumen_entrenamiento(bundle_mnist)
    assert e_img["tipo_dato"] == "image"
    assert e_img["tarea"] == "classification"
    assert e_img["forma_entrada"] == [1, 28, 28]
    assert e_img["num_caracteristicas"] == 784

    e_desb = ent.resumen_entrenamiento(bundle_desbalanceado)
    assert e_desb["desbalance"]["hay_desbalance"] is True
    assert e_desb["desbalance"]["ratio"] >= dm.IMBALANCE_WARN_RATIO
    assert e_desb["pesos_de_clase"]["rara"] > e_desb["pesos_de_clase"]["comun"]
    assert any("desbalancead" in a.lower() for a in e_desb["avisos"])


# ---------------------------------------------------------------------------
# Reglas sin Ollama
# ---------------------------------------------------------------------------


def test_reglas_sin_ollama_se_adaptan_al_dataset(bundle_iris, bundle_wine, bundle_mnist, bundle_desbalanceado):
    p_iris = ent.aconsejar_entrenamiento(bundle_iris)
    assert p_iris["llm"]["provider"] == "reglas"
    cfg_iris = p_iris["train_config"]
    assert isinstance(cfg_iris, engine.TrainConfig)
    assert cfg_iris.hidden_layers == (16,)  # pocas filas -> red chica
    assert cfg_iris.class_weights is False
    assert cfg_iris.augment is False
    assert cfg_iris.patience == 15
    assert all(p_iris["decisiones"][c]["explicacion"] for c in ent.CAMPOS_DECISION)

    p_desb = ent.aconsejar_entrenamiento(bundle_desbalanceado)
    assert p_desb["train_config"].class_weights is True
    assert p_desb["train_config"].augment is False
    assert "desbalance" in p_desb["decisiones"]["class_weights"]["explicacion"].lower()

    # Prioridad del chat ("no_falsas_alarmas") evita amplificar la clase minoritaria.
    p_desb_fa = ent.aconsejar_entrenamiento(bundle_desbalanceado, prioridad={"prioridad": "no_falsas_alarmas"})
    assert p_desb_fa["train_config"].class_weights is False

    p_wine = ent.aconsejar_entrenamiento(bundle_wine)
    assert p_wine["train_config"].class_weights is False
    assert p_wine["train_config"].augment is False

    p_img = ent.aconsejar_entrenamiento(bundle_mnist)
    assert p_img["train_config"].augment is True
    assert p_img["train_config"].batch_norm is True
    assert p_img["train_config"].hidden_layers == (128,)


# ---------------------------------------------------------------------------
# LLM + validación estricta
# ---------------------------------------------------------------------------


def test_llm_valido_se_respeta_y_pasa_esquema_cerrado(monkeypatch, bundle_mnist):
    calls = _fake_ollama(monkeypatch, {
        "resumen": "Propongo entrenar una red para imágenes con 1600 ejemplos de entrenamiento.",
        "hidden_layers": {"valor": "128", "explicacion": "Una capa de 128 neuronas basta tras las convoluciones."},
        "learning_rate": {"valor": 0.001, "explicacion": "Paso estable de 0.001 para entrenar sin oscilaciones."},
        "dropout": {"valor": 0.3, "explicacion": "Apagar el 30 % de neuronas evita que memorice dígitos."},
        "weight_decay": {"valor": 0.0001, "explicacion": "Penalización L2 ligera de 0.0001."},
        "class_weights": {"valor": False, "explicacion": "Las clases tienen 160 ejemplos cada una."},
        "augment": {"valor": True, "explicacion": "Pequeñas rotaciones mejoran la generalización."},
        "batch_norm": {"valor": True, "explicacion": "BatchNorm estabiliza el entrenamiento de imágenes."},
        "patience": {"valor": 10, "explicacion": "Esperar 10 épocas evita cortar antes de tiempo."},
    })
    prop = ent.aconsejar_entrenamiento(bundle_mnist)
    assert prop["llm"]["provider"] == "ollama"
    assert prop["llm"]["decisiones_llm"] == 8
    assert prop["llm"]["rechazadas"] == 0
    assert prop["train_config"].dropout == 0.3
    assert prop["train_config"].augment is True
    schema = calls[0]["schema"]
    assert set(schema["properties"]["hidden_layers"]["properties"]["valor"]["enum"]) == set(ent.OPCIONES_CAPAS)


def test_valores_inventados_o_incompatibles_se_rechazan(monkeypatch, bundle_iris, bundle_wine):
    _fake_ollama(monkeypatch, {
        "resumen": "El dataset tiene 9876 filas inventadas.",
        "hidden_layers": {"valor": "512, 512", "explicacion": "Red gigante inventada."},
        "learning_rate": {"valor": 0.5, "explicacion": "Tasa fuera de rango."},
        "dropout": {"valor": 0.9, "explicacion": "Dropout extremo."},
        "weight_decay": {"valor": -1.0, "explicacion": "Negativo inválido."},
        "class_weights": {"valor": True, "explicacion": "No hay desbalance en Iris."},
        "augment": {"valor": True, "explicacion": "Augment no aplica a tablas."},
        "batch_norm": {"valor": True, "explicacion": "Hay 9876 filas en el archivo."},  # valor ok, número inventado
        "patience": {"valor": 999, "explicacion": "Paciencia fuera de rango."},
    })
    prop = ent.aconsejar_entrenamiento(bundle_iris)
    # Los 7 valores inválidos/incompatibles se rechazan y caen a reglas.
    assert prop["llm"]["rechazadas"] == 7
    assert prop["llm"]["decisiones_reglas"] == 7
    assert prop["llm"]["decisiones_llm"] == 1  # solo batch_norm=True es opción válida
    assert prop["llm"]["textos_descartados"] == 2  # resumen + explicación de batch_norm con 9876
    assert "9876" not in prop["resumen"]
    assert "9876" not in prop["decisiones"]["batch_norm"]["explicacion"]
    assert prop["train_config"].hidden_layers == (16,)
    assert prop["train_config"].augment is False
    assert prop["train_config"].class_weights is False

    # En regresión también se rechaza class_weights=True.
    _fake_ollama(monkeypatch, {
        "resumen": "Regresión.",
        "hidden_layers": {"valor": "64, 32", "explicacion": "Dos capas moderadas."},
        "learning_rate": {"valor": 0.001, "explicacion": "Estándar."},
        "dropout": {"valor": 0.2, "explicacion": "Regularización."},
        "weight_decay": {"valor": 0.0001, "explicacion": "L2 suave."},
        "class_weights": {"valor": True, "explicacion": "Pesos en regresión."},
        "augment": {"valor": False, "explicacion": "No aplica."},
        "batch_norm": {"valor": False, "explicacion": "No hace falta."},
        "patience": {"valor": 10, "explicacion": "Margen suficiente."},
    })
    prop_reg = ent.aconsejar_entrenamiento(bundle_wine)
    assert prop_reg["train_config"].class_weights is False
    assert prop_reg["llm"]["rechazadas"] == 1


def test_si_ollama_falla_no_rompe_y_usa_reglas(monkeypatch, bundle_iris):
    _fake_ollama(monkeypatch, TimeoutError("sin respuesta"))
    prop = ent.aconsejar_entrenamiento(bundle_iris)
    assert prop["llm"]["provider"] == "reglas"
    assert "TimeoutError" in prop["llm"]["motivo"]
    assert prop["train_config"].hidden_layers == (16,)


# ---------------------------------------------------------------------------
# UI (tarjeta Aplicar / Descartar y controles de la pestaña Entrenamiento)
# ---------------------------------------------------------------------------


def test_ui_tarjeta_aplicar_y_descartar(bundle_desbalanceado):
    propuesta, md_upd, box_upd = app.sugerir_entrenamiento(bundle_desbalanceado)
    assert box_upd["visible"] is True
    assert md_upd["visible"] is True
    assert "Pesos por clase" in md_upd["value"]

    out = app.aplicar_consejo_entrenamiento(propuesta)
    # Orden: lr, batch, epochs, optim, wd, hidden, dropout, patience, bn, sched, clip, cw, aug, state, box, status
    (lr_v, batch_v, epochs_v, optim_v, wd_v, hidden_v, dropout_v, patience_v,
     bn_v, sched_v, clip_v, cw_v, aug_v, adv_state, adv_box, status_msg) = out

    cfg = propuesta["train_config"]
    assert lr_v == cfg.learning_rate
    assert batch_v == cfg.batch_size
    assert epochs_v == cfg.epochs
    assert optim_v == cfg.optimizer
    assert wd_v == cfg.weight_decay
    assert hidden_v == ", ".join(map(str, cfg.hidden_layers))
    assert dropout_v == cfg.dropout
    assert patience_v == cfg.patience
    assert bn_v is cfg.batch_norm
    assert sched_v is (cfg.lr_scheduler == "plateau")
    assert clip_v == cfg.grad_clip
    assert cw_v is True
    assert aug_v is False
    assert adv_state is None
    assert adv_box["visible"] is False
    assert "aplicada" in status_msg.lower()

    state_d, box_d = app.descartar_consejo_entrenamiento()
    assert state_d is None and box_d["visible"] is False


def test_build_demo_incluye_tarjeta_entrenamiento():
    demo = app.build_demo()
    assert demo is not None


def test_train_config_propuesta_entrena_con_motor_real(tmp_path, bundle_iris, bundle_mnist):
    for bundle, max_ep in ((bundle_iris, 3), (bundle_mnist, 1)):
        prop = ent.aconsejar_entrenamiento(bundle)
        cfg = prop["train_config"]
        cfg.epochs = max_ep
        cfg.checkpoint_path = tmp_path / f"{bundle.kind}.pt"
        result = engine.train(bundle, cfg)
        assert len(result.history) >= 1 and result.checkpoint_path.exists()
