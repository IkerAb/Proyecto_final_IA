"""Pruebas de métricas, UI y benchmarks (Integrante 3), usando el doble de prueba del motor."""

import numpy as np
import pandas as pd
import pytest

import data_manager as dm
import metrics
import presets
from tests import fake_engine


def test_confusion_and_classification_metrics_by_hand():
    y_true = np.array([0, 0, 1, 1, 2])
    proba = np.eye(3)[[0, 1, 1, 1, 0]]  # predicciones 0,1,1,1,0
    res = metrics.classification_metrics(y_true, proba, ["a", "b", "c"])
    assert res["confusion_matrix"].tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert res["accuracy"] == pytest.approx(3 / 5)
    # precisión: a=1/2, b=2/3, c=0 ; recall: a=1/2, b=1, c=0
    assert res["precision_macro"] == pytest.approx((0.5 + 2 / 3 + 0) / 3)
    assert res["recall_macro"] == pytest.approx((0.5 + 1 + 0) / 3)


def test_regression_metrics_by_hand():
    res = metrics.regression_metrics([1, 2, 3, 4], [1, 2, 3, 5])
    assert res["mae"] == pytest.approx(0.25)
    assert res["rmse"] == pytest.approx(0.5)
    assert res["r2"] == pytest.approx(1 - 1 / 5)


def test_parse_hidden_layers():
    assert presets.parse_hidden_layers("128, 64") == (128, 64)
    assert presets.parse_hidden_layers("") == ()
    with pytest.raises(ValueError):
        presets.parse_hidden_layers("0")


@pytest.fixture
def app_module(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    monkeypatch.setattr(app, "CHECKPOINT_DIR", tmp_path)
    return app


class _Req:
    session_hash = "pruebas123"


@pytest.mark.parametrize("name", list(dm.BUILTIN_DATASETS))
def test_full_ui_flow_with_fake_engine(app_module, name):
    app = app_module
    raw, *_ = app.load_source(app.SOURCE_BUILTIN, name, None)
    spec = dm.BUILTIN_DATASETS[name]
    bundle, md, report, dist = app.prepare_data(raw, spec["target"], spec["task"], [], 42, 28, 10, "standard", True)
    assert "Train" in md and report["leakage"]["particiones_disjuntas"]
    hp = presets.PRESETS[name]
    steps = list(app.run_training(bundle, hp["learning_rate"], hp["batch_size"], 5, "adam", 0.0, "16", 0.1, 3, 42, _Req()))
    loss_df, status, result, hp_used = steps[-1]
    assert result is not None and len(loss_df) == 2 * len(result.history)
    assert steps[0][0] is None  # sin historial no se envía un DataFrame vacío al plot
    assert "Terminado" in status
    out = app.evaluate(bundle, result, hp_used, [])
    eval_res, headline, table, *_rest, runs, runs_df = out
    assert "Test Set aislado" in headline and len(runs_df) == 1
    img, row, sample_md, label = app.show_sample(bundle, eval_res, 0)
    assert "real" in sample_md


def test_training_uses_real_engine(monkeypatch, tmp_path):
    monkeypatch.delenv("AUTOML_ENGINE", raising=False)
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    monkeypatch.setattr(app, "CHECKPOINT_DIR", tmp_path)
    bundle = dm.load_builtin("Iris")
    loss_df, status, result, _hp = list(
        app.run_training(bundle, 1e-2, 16, 8, "adam", 0.0, "16", 0.0, 8, 42, _Req())
    )[-1]
    assert result is not None and "Terminado" in status
    assert result.history[-1].train_loss < result.history[0].train_loss
    assert len(loss_df) == 2 * len(result.history)


def test_benchmark_script_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    from scripts import benchmark

    rows = benchmark.run(["Iris"], out_dir=tmp_path, epochs=3)
    assert rows[0]["dataset"] == "Iris" and (tmp_path / "benchmarks.md").exists()
