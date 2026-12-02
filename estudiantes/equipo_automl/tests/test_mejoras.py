"""Pruebas de las mejoras: opciones del motor, augmentation, balance, métricas nuevas, búsqueda
de hiperparámetros, benchmarks con varias semillas y las funciones nuevas de la app."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import busqueda
import data_manager as dm
import metrics
import trainer_engine as engine


def _config(tmp_path, **kwargs):
    return engine.TrainConfig(checkpoint_path=tmp_path / "m.pt", **kwargs)


# ----------------------------- motor -----------------------------


def test_defaults_keep_original_model(tmp_path):
    cfg = engine.TrainConfig()
    assert (cfg.batch_norm, cfg.lr_scheduler, cfg.grad_clip, cfg.class_weights, cfg.augment) == (
        False, "none", 0.0, False, False,
    )
    model = engine.build_model("tabular", (4,), 3, (8,), 0.0)
    assert not any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    assert model.model_config["batch_norm"] is False


def test_batch_norm_layers_and_checkpoint_roundtrip(tmp_path):
    assert any(isinstance(m, nn.BatchNorm2d) for m in engine.build_model("image", (1, 28, 28), 10, (16,), 0.1, True).modules())
    bundle = dm.load_builtin("Iris", seed=0)
    result = engine.train(bundle, _config(tmp_path, epochs=5, batch_size=16, hidden_layers=(8,), batch_norm=True))
    model, blob = engine.load_checkpoint(result.checkpoint_path)
    assert blob["model_config"]["batch_norm"] is True
    assert any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    np.testing.assert_allclose(
        engine.predict(model, bundle.X_test, "classification"),
        engine.predict(result.model, bundle.X_test, "classification"),
        atol=1e-6,
    )


def test_old_checkpoint_without_batch_norm_key_still_loads(tmp_path):
    bundle = dm.load_builtin("Iris", seed=0)
    result = engine.train(bundle, _config(tmp_path, epochs=2, hidden_layers=(8,)))
    blob = torch.load(result.checkpoint_path, weights_only=False)
    del blob["model_config"]["batch_norm"]
    torch.save(blob, tmp_path / "viejo.pt")
    model, _ = engine.load_checkpoint(tmp_path / "viejo.pt")
    assert not any(isinstance(m, nn.BatchNorm1d) for m in model.modules())


def test_batch_norm_survives_last_batch_of_one(tmp_path):
    bundle = dm.load_builtin("Iris", seed=0)  # 120 filas de Train
    result = engine.train(bundle, _config(tmp_path, epochs=2, batch_size=7, batch_norm=True))  # 120 = 17·7 + 1
    assert len(result.history) == 2


def test_scheduler_clip_and_class_weights_train(tmp_path):
    bundle = dm.load_builtin("Iris", seed=0)
    result = engine.train(
        bundle,
        _config(tmp_path, epochs=15, learning_rate=1e-2, batch_size=16, hidden_layers=(16,),
                lr_scheduler="plateau", scheduler_patience=1, grad_clip=1.0, class_weights=True),
    )
    assert result.history[-1].train_loss < result.history[0].train_loss


@pytest.mark.parametrize("bad", [{"lr_scheduler": "coseno"}, {"grad_clip": -1.0}, {"batch_norm": True, "batch_size": 1}])
def test_invalid_improvement_options(tmp_path, bad):
    with pytest.raises(ValueError):
        engine.train(dm.load_builtin("Iris"), _config(tmp_path, epochs=1, **bad))


def test_engine_uses_bundle_class_weights(tmp_path, monkeypatch):
    """El motor no recalcula los pesos: usa los del Data Manager (ajustados solo con Train)."""
    bundle = dm.load_builtin("Iris", seed=0)
    seen = {}
    original = nn.CrossEntropyLoss

    def spy(*args, weight=None, **kwargs):
        seen["weight"] = weight
        return original(*args, weight=weight, **kwargs)

    monkeypatch.setattr(engine.nn, "CrossEntropyLoss", spy)
    engine.train(bundle, _config(tmp_path, epochs=1, hidden_layers=(8,), class_weights=True))
    np.testing.assert_allclose(seen["weight"].numpy(), bundle.class_weights, rtol=1e-6)
    engine.train(bundle, _config(tmp_path, epochs=1, hidden_layers=(8,)))
    assert seen["weight"] is None  # apagado por defecto


# ----------------------------- datos -----------------------------


def test_augment_images_keeps_shape_and_identity_without_noise():
    x = torch.randn(5, 1, 28, 28)
    assert dm.augment_images(x).shape == x.shape
    assert not torch.allclose(dm.augment_images(x), x)
    torch.testing.assert_close(dm.augment_images(x, max_shift=0.0, max_degrees=0.0), x, atol=1e-4, rtol=0)


def test_augmentation_only_touches_train(tmp_path, monkeypatch):
    bundle = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    calls = []
    original = dm.augment_images
    monkeypatch.setattr(dm, "augment_images", lambda b: calls.append(len(b)) or original(b))
    engine.train(bundle, _config(tmp_path, epochs=1, batch_size=256, hidden_layers=(16,), augment=True))
    assert sum(calls) == len(bundle.y_train)  # nunca se aumentan Val ni Test


def test_imbalance_warning_reaches_the_ui(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    df = pd.read_csv(dm.DATASETS_DIR / "winequality-red.csv", sep=";")
    path = tmp_path / "wine.csv"
    df.to_csv(path, index=False)
    raw = {"kind": "tabular", "path": str(path), "name": "wine.csv"}
    bundle, md, report, _dist = app.prepare_data(raw, "quality", "classification", [], 42, 28, 10, "standard", True)
    assert report["avisos"] and all(f"⚠️ {a}" in md for a in report["avisos"])
    assert "Pesos por clase" in md
    assert "balance" not in report  # un solo reporte de balance: el del Data Manager


# ----------------------------- métricas -----------------------------


def test_top_k_and_auc_by_hand():
    y = np.array([0, 1, 2])
    proba = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    assert metrics.top_k_accuracy(y, proba, 1) == pytest.approx(1 / 3)
    assert metrics.top_k_accuracy(y, proba, 2) == pytest.approx(2 / 3)
    assert metrics.roc_auc_binary([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert metrics.roc_auc_binary([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert math.isnan(metrics.roc_auc_binary([1, 1], [0.2, 0.9]))
    perfect = np.eye(3)
    assert metrics.roc_auc_macro(y, perfect) == pytest.approx(1.0)


def test_extra_metrics_in_summary():
    clf = metrics.classification_metrics(np.arange(5), np.eye(5), list("abcde"))
    assert clf["top3_accuracy"] == 1.0 and clf["auc_macro"] == pytest.approx(1.0)
    assert {"auc_macro", "top3_accuracy"} <= set(metrics.summary_rows(clf, "classification")["métrica"])
    reg = metrics.regression_metrics([1, 2, 3, 4], [2, 3, 4, 5])
    assert reg["sesgo"] == pytest.approx(1.0) and reg["error_mediano"] == pytest.approx(1.0)


# ----------------------------- búsqueda -----------------------------


def test_sample_hparams_is_reproducible_and_in_range():
    a = busqueda.sample_hparams(np.random.default_rng(3))
    b = busqueda.sample_hparams(np.random.default_rng(3))
    assert a == b
    assert 1e-4 <= a["learning_rate"] <= 3e-2
    assert a["batch_size"] in busqueda.SEARCH_SPACE["batch_size"][1]


def test_random_search_picks_lowest_val_loss_and_never_reads_test(tmp_path, monkeypatch):
    bundle = dm.load_builtin("Iris", seed=0)
    monkeypatch.setattr(engine, "predict", lambda *a, **k: pytest.fail("la búsqueda no debe predecir sobre Test"))
    seen = []
    search = busqueda.random_search(
        bundle, engine, {"epochs": 4, "patience": 3, "seed": 0}, n_trials=3, seed=1,
        checkpoint_path=tmp_path / "ganador.pt", on_trial_end=lambda t, b: seen.append(t.number),
    )
    assert seen == [1, 2, 3]
    assert search.best.best_val_loss == min(t.best_val_loss for t in search.trials)
    assert search.checkpoint_path == tmp_path / "ganador.pt" and search.checkpoint_path.exists()
    table = busqueda.trials_table(search.trials)
    assert list(table.columns) == busqueda.TRIAL_COLUMNS and table.iloc[0]["intento"] == search.best.number


def test_random_search_can_stop():
    search = busqueda.random_search(dm.load_builtin("Iris"), engine, {"epochs": 2}, n_trials=5, should_stop=lambda: True)
    assert search.stopped and search.best is None and search.trials == []


def test_search_script(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    from scripts import busqueda_hparams

    out = busqueda_hparams.run("Iris", n_trials=2, epochs=3, seed=0, out_dir=tmp_path)
    assert out["mejor_intento"] in (1, 2) and "accuracy" in out["test"]
    assert (tmp_path / "busqueda_iris.md").read_text().startswith("## Búsqueda")


# ----------------------------- benchmarks y app -----------------------------


def test_benchmark_with_several_seeds(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    from scripts import benchmark

    rows = benchmark.run(["Iris"], out_dir=tmp_path, epochs=3, seeds=[1, 2])
    assert rows[0]["semillas"] == [1, 2] and len(rows[0]["corridas"]) == 2
    assert set(rows[0]["test_desv"]) == {"accuracy", "f1_macro"}
    assert "±" in (tmp_path / "benchmarks.md").read_text()


class _Req:
    session_hash = "mejoras123"


@pytest.fixture
def app_module(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    monkeypatch.setattr(app, "CHECKPOINT_DIR", tmp_path)
    return app


def _trained(app, name="Iris"):
    raw, *_ = app.load_source(app.SOURCE_BUILTIN, name, None)
    spec = dm.BUILTIN_DATASETS[name]
    bundle, *_ = app.prepare_data(raw, spec["target"], spec["task"], [], 42, 28, 10, "standard", True)
    *_, result, hp = list(app.run_training(bundle, 1e-2, 16, 3, "adam", 0.0, "16", 0.0, 3, 42, _Req(),
                                           True, True, 1.0, True, False))[-1]
    eval_res, *_rest, runs, _df = app.evaluate(bundle, result, hp, [])
    return bundle, result, hp, eval_res, runs


def test_app_passes_improvements_and_shows_them(app_module):
    bundle, result, hp, eval_res, runs = _trained(app_module)
    assert hp["batch_norm"] and hp["lr_scheduler"] == "plateau" and hp["class_weights"]
    assert runs[-1]["mejoras"].split() == ["BN", "sched", "clip", "pesos"]


def test_app_predict_own_row_and_export(app_module):
    app = app_module
    bundle, result, hp, eval_res, runs = _trained(app)
    template = app.row_template(bundle)["value"]
    md, label = app.predict_row(bundle, result, template)
    assert "Predicción" in md and label["visible"]
    blank = template.copy().astype(object)
    blank.iloc[0, 0] = ""  # celda vacía → se imputa con la mediana de Train
    assert "Predicción" in app.predict_row(bundle, result, blank)[0]
    json_path, csv_path = app.export_results(bundle, result, hp, eval_res, runs)
    assert "accuracy" in pd.read_json(json_path, typ="series")["test"]
    assert len(pd.read_csv(csv_path)) == 1


def test_app_search_flow(app_module):
    app = app_module
    raw, *_ = app.load_source(app.SOURCE_BUILTIN, "Iris", None)
    bundle, *_ = app.prepare_data(raw, "species", "classification", [], 42, 28, 10, "standard", True)
    steps = list(app.run_search(bundle, 2, 3, 2, 0, 42, _Req()))
    table, status, *hp_values, result, hp = steps[-1]
    assert "Ganador" in status and len(table) == 2
    assert len(hp_values) == len(app.HP_FIELDS) and result is not None
    assert hp["origen"].startswith("AutoML")
