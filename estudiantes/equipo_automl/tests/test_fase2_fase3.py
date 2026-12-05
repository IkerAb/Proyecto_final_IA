"""Pruebas de Fase 2 (fixes de intake y app) y Fase 3 (Auto-Train unificado y handoff a uso_red)."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import busqueda
import data_manager as dm
import trainer_engine as real_engine
from asistente import chat
from intake import convert, llm_client
from intake.context_loader import load_context
from intake.gate import run_intake
from tests import fake_engine


class _Req:
    session_hash = "fase23_test"


@pytest.fixture
def app_module(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    monkeypatch.setattr(app, "CHECKPOINT_DIR", tmp_path)
    return app


def _imbalanced_bundle(seed: int = 0) -> dm.DataBundle:
    rng = np.random.default_rng(seed)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # ~10:1 desbalance en Train
    y = np.array(["neg"] * 108 + ["pos"] * 12)
    x1[-12:] += 2.0
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    return dm.prepare_tabular(df, "target", task="classification", seed=seed)


# ---------------------------------------------------------------------------
# Fase 2: intake y app
# ---------------------------------------------------------------------------


def test_xlsx_multi_sheet_inspects_selected_sheet(tmp_path, monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")
    path = tmp_path / "multi_decimal.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame({"info": ["notas"]}).to_excel(writer, sheet_name="portada", index=False)
        pd.DataFrame({"medida": ["1,5", "2,5"], "target": ["si", "no"]}).to_excel(
            writer, sheet_name="datos", index=False
        )

    first = run_intake(path)
    assert first.status == "needs_answer"
    assert any(q.id == "sheet" for q in first.questions)

    # Tras elegir la hoja 2, ahora sí detecta la coma decimal en "medida" y sugiere target
    second = run_intake(path, answers={"sheet": "datos"})
    assert second.status == "needs_answer"
    dec_ids = [e.id for e in second.proposed_edits if e.op == "replace_decimal_comma"]
    assert dec_ids == ["decimal_comma_medida"]
    assert second.suggested_target == "target"

    third = run_intake(path, answers={"sheet": "datos", "confirm_edits": "decimal_comma_medida"})
    assert third.status == "translated"
    df = pd.read_csv(third.output_path)
    assert df["medida"].tolist() == [1.5, 2.5]


def test_tar_path_traversal_rejected(tmp_path):
    tar_path = tmp_path / "evil.tar"
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo("../evil.png")
        data = b"png"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="Ruta no permitida"):
        convert._extract_tar_safe(tar_path, tmp_path / "out")


def test_context_label_sources_excludes_unimplemented():
    ctx = load_context()
    assert ctx["images"]["label_sources"] == ["parent_folder", "filename_prefix"]
    assert "sidecar_csv" not in ctx["images"]["label_sources"]


def test_llm_client_mock_vs_ollama_fallback_metadata(monkeypatch):
    summary = {"columns": ["a", "target"], "sheets": []}
    heuristic = {"questions": [], "proposed_edits": [], "warnings": [], "suggested_target": "target"}

    monkeypatch.setattr(llm_client, "resolve_provider", lambda: "mock")
    _, meta_mock = llm_client.propose_decision(summary, heuristic)
    assert meta_mock == {"used": True, "provider": "mock", "calls": 0, "fallback": False}

    monkeypatch.setattr(llm_client, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(llm_client, "ollama_healthy", lambda: False)
    _, meta_fb = llm_client.propose_decision(summary, heuristic)
    assert meta_fb == {"used": False, "provider": "mock", "calls": 0, "fallback": True}


def test_continue_intake_requires_explicit_extra_question(app_module, tmp_path):
    app = app_module
    nested_json = tmp_path / "nested.json"
    nested_json.write_text(
        json.dumps([{"meta": {"a": 1}, "y": "si"}, {"meta": {"a": 2}, "y": "no"}]),
        encoding="utf-8",
    )

    out = app.load_source(app.SOURCE_UPLOAD, "Iris", str(nested_json))
    pending = out[7]
    extra_update = out[11]
    assert pending["status"] == "needs_answer"
    assert extra_update["visible"] is True
    assert extra_update["choices"] == ["flatten_once", "reject"]

    # Sin responder nested_json, no debe auto-contestar en silencio
    with pytest.raises(gr.Error, match="Responde"):
        app.continue_intake(pending, None, [])

    # Si elige rechazar, respeta el rechazo
    with pytest.raises(gr.Error, match="rechazado"):
        app.continue_intake(pending, None, [], "reject")

    # Con respuesta explícita, aplana y traduce
    done = app.continue_intake(pending, None, ["flatten_json_once"], "flatten_once")
    assert done[0]["kind"] == "tabular"

    # Caso image_label_source con filename_prefix
    img_dir = tmp_path / "prefijos"
    img_dir.mkdir()
    Image.new("L", (8, 8), color=10).save(img_dir / "cat_01.png")
    Image.new("L", (8, 8), color=20).save(img_dir / "dog_01.png")
    out_img = app.load_source(app.SOURCE_UPLOAD, "Iris", str(img_dir))
    pending_img = out_img[7]
    with pytest.raises(gr.Error, match="Responde"):
        app.continue_intake(pending_img, None, [])

    done_img = app.continue_intake(pending_img, None, [], "filename_prefix")
    assert done_img[0]["kind"] == "image"


def test_load_source_surfaces_intake_warnings_on_passthrough(app_module, tmp_path):
    app = app_module
    zip_path = tmp_path / "skew.zip"
    buf = io.BytesIO()
    Image.new("L", (8, 8), color=15).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("cat/c0.png", png_bytes)
        for i in range(11):
            zf.writestr(f"dog/d{i}.png", png_bytes)

    raw, *_rest = app.load_source(app.SOURCE_UPLOAD, "Iris", str(zip_path))
    info_md = _rest[5]
    assert raw["kind"] == "image"
    assert "Desbalance de clases" in info_md


# ---------------------------------------------------------------------------
# Fase 3: Auto-Train unificado y handoff a uso_red
# ---------------------------------------------------------------------------


def test_recommend_search_strategy_covers_tasks_and_priorities():
    reg = dm.load_builtin("Wine Quality (tinto)", seed=0)
    s_reg = busqueda.recommend_search_strategy(reg, "no_perder_casos")
    assert s_reg["scoring"] == "val_loss"
    assert s_reg["class_weights_mode"] == "off"

    iris = dm.load_builtin("Iris", seed=0)
    s_bal = busqueda.recommend_search_strategy(iris, None)
    assert s_bal["scoring"] == "val_loss"
    assert s_bal["class_weights_mode"] == "off"

    s_rec = busqueda.recommend_search_strategy(iris, {"prioridad": "no_perder_casos", "descripcion": "..."})
    assert s_rec["scoring"] == "val_recall_macro"
    assert s_rec["class_weights_mode"] == "on"

    s_prec = busqueda.recommend_search_strategy(iris, "no_falsas_alarmas")
    assert s_prec["scoring"] == "val_precision_macro"
    assert s_prec["class_weights_mode"] == "search"

    s_eq = busqueda.recommend_search_strategy(iris, "equilibrio")
    assert s_eq["scoring"] == "val_f1_macro"
    assert s_eq["class_weights_mode"] == "search"

    imb = _imbalanced_bundle(seed=0)
    s_imb = busqueda.recommend_search_strategy(imb, None)
    assert s_imb["scoring"] == "val_f1_macro"
    assert s_imb["class_weights_mode"] == "search"
    assert s_imb["imbalance_ratio"] >= 3.0

    mnist = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    s_img = busqueda.recommend_search_strategy(mnist, None)
    assert s_img["augment"] is True
    assert s_img["n_trials"] == 6


def test_random_search_val_scoring_and_retrain_never_touches_test(tmp_path, monkeypatch):
    bundle = _imbalanced_bundle(seed=1)
    real_predict = real_engine.predict
    seen_shapes = []

    def guarded_predict(model, X, task, batch_size=256):
        if np.asarray(X).shape == bundle.X_test.shape and np.allclose(X, bundle.X_test):
            pytest.fail("random_search no debe predecir sobre Test")
        seen_shapes.append(np.asarray(X).shape)
        return real_predict(model, X, task, batch_size=batch_size)

    monkeypatch.setattr(real_engine, "predict", guarded_predict)
    statuses = []
    search = busqueda.random_search(
        bundle,
        real_engine,
        {"epochs": 2, "patience": 2, "seed": 0},
        n_trials=2,
        seed=4,
        checkpoint_path=tmp_path / "winner.pt",
        scoring="val_f1_macro",
        retrain_epochs=5,
        on_status=statuses.append,
    )
    assert len(seen_shapes) == 2 and all(s == bundle.X_val.shape for s in seen_shapes)
    assert search.meta["scoring"] == "val_f1_macro"
    assert search.meta["retrained"] is True
    assert search.meta["retrain_epochs"] == 5
    assert len(search.best_result.history) == 5
    assert search.checkpoint_path == tmp_path / "winner.pt" and search.checkpoint_path.exists()
    assert any("Reentrenando ganador" in msg for msg in statuses)

    table = busqueda.trials_table(search.trials)
    assert list(table.columns) == busqueda.TRIAL_COLUMNS
    assert table.iloc[0]["intento"] == search.best.number


def test_auto_train_and_app_run_search_with_priority(app_module):
    app = app_module
    bundle = _imbalanced_bundle(seed=2)
    prio = {"prioridad": "no_perder_casos", "descripcion": chat.PRIORIDADES["no_perder_casos"]}

    auto_res = busqueda.auto_train(
        bundle,
        fake_engine,
        prioridad=prio,
        n_trials=2,
        search_epochs=2,
        final_epochs=4,
        patience=2,
        seed=0,
    )
    assert auto_res.best is not None
    assert auto_res.best.hparams["class_weights"] is True
    assert auto_res.meta["scoring"] == "val_recall_macro"
    assert auto_res.meta["retrained"] is True

    steps = list(
        app.run_search(
            bundle, 2, 2, 2, 0, 42, _Req(),
            prioridad=prio, auto_mode=True, retrain_epochs=4,
        )
    )
    table, status, *hp_values, result, hp = steps[-1]
    assert len(table) == 2
    assert "Auto-Train" in hp["origen"]
    assert hp["criterio"] == busqueda.SCORING_LABELS["val_recall_macro"]
    assert "Ganador" in status and result is not None
    assert len(hp_values) == len(app.HP_FIELDS)

    ctx = chat.contexto_sesion(
        raw={"kind": "tabular", "name": "imbalanced.csv"},
        bundle=bundle,
        result=result,
        hp=hp,
        prioridad=prio,
    )
    assert ctx["entrenamiento"]["origen"] == hp["origen"]
    assert ctx["entrenamiento"]["criterio"] == hp["criterio"]


def test_build_demo_wires_auto_train_and_uso_red(app_module):
    demo = app_module.build_demo()
    labels = {getattr(b, "label", None) for b in demo.blocks.values()}
    assert any("Auto-Train inteligente" in str(lbl) for lbl in labels if lbl)
    assert any("reentrenamiento final" in str(lbl) for lbl in labels if lbl)


def test_build_search_space_adapts_to_dataset_size_and_kind():
    iris = dm.load_builtin("Iris", seed=0)  # n_train=120
    assert busqueda.recommended_batch_size(iris) == 16
    sp_default = busqueda.build_search_space(iris)
    assert "batch_size" not in sp_default
    assert "grad_clip" in sp_default

    sp_small = busqueda.build_search_space(
        iris, class_weights_mode="search", include_optimizer=True, tune_batch_size=True
    )
    assert () in sp_small["hidden_layers"][1]
    assert 256 not in sp_small["batch_size"][1]
    assert "class_weights" in sp_small and "optimizer" in sp_small and "grad_clip" in sp_small

    mnist = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    assert busqueda.recommended_batch_size(mnist) == 64
    sp_img = busqueda.build_search_space(mnist)
    assert () not in sp_img["hidden_layers"][1]
    assert "optimizer" not in sp_img

    class _LargeBundle:
        y_train = np.zeros(12000)
        kind = "tabular"
        task = "classification"

    assert busqueda.recommended_batch_size(_LargeBundle()) == 128
    sp_large = busqueda.build_search_space(_LargeBundle(), tune_batch_size=True)
    assert 256 in sp_large["batch_size"][1]
    assert (256, 128) in sp_large["hidden_layers"][1]


def test_successive_halving_prunes_rounds_saves_epochs_and_never_reads_test(tmp_path, monkeypatch):
    bundle = dm.load_builtin("Iris", seed=0)
    monkeypatch.setattr(real_engine, "predict", lambda *a, **k: pytest.fail("val_loss no debe llamar predict"))
    base = {**busqueda.DEFAULT_HPARAMS, "patience": 8, "seed": 0}
    res = busqueda.successive_halving(
        bundle,
        real_engine,
        base,
        n_candidates=6,
        min_epochs=3,
        max_epochs=9,
        halving_factor=2,
        seed=1,
        checkpoint_path=tmp_path / "sh_win.pt",
        retrain_epochs=12,
        include_baseline=True,
    )
    assert res.meta["method"] == "successive_halving"
    assert res.meta["rounds"] >= 2
    assert res.meta["epochs_saved"] > 0
    assert res.meta["retrained"] is True
    assert res.trials[0].round == 1
    assert res.trials[0].hparams["learning_rate"] == base["learning_rate"]
    assert res.best.round == res.meta["rounds"]
    assert res.checkpoint_path == tmp_path / "sh_win.pt" and res.checkpoint_path.exists()
    table = busqueda.trials_table(res.trials)
    assert list(table.columns) == busqueda.TRIAL_COLUMNS


def test_analyze_trials_ranks_decisive_hyperparameter():
    trials = []
    for i, (lr, drop, loss) in enumerate(
        [
            (1e-4, 0.0, 0.90),
            (3e-4, 0.2, 0.70),
            (1e-3, 0.1, 0.50),
            (3e-3, 0.0, 0.30),
            (1e-2, 0.2, 0.15),
            (3e-2, 0.1, 0.08),
        ],
        start=1,
    ):
        trials.append(
            busqueda.Trial(
                number=i,
                hparams={"learning_rate": lr, "dropout": drop, "hidden_layers": (32,), "batch_size": 32},
                best_val_loss=loss,
                val_metric=1.0 - loss,
                epochs_run=5,
                best_epoch=5,
                seconds=0.1,
            )
        )
    ranked = busqueda.analyze_trials(trials)
    assert ranked[0]["param"] == "learning_rate"
    assert ranked[0]["impact"] > 0.9


def test_benchmark_automl_script_runs_with_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    from scripts import benchmark_automl

    payload = benchmark_automl.run(
        datasets=("iris", "wine"),
        seeds=(42,),
        n_trials=3,
        search_epochs=3,
        final_epochs=6,
        out_dir=tmp_path,
    )
    assert len(payload["rows"]) == 2
    assert (tmp_path / "benchmark_automl.json").exists()
    md = (tmp_path / "benchmark_automl.md").read_text(encoding="utf-8")
    assert "Benchmark AutoML" in md and "Sensibilidad de hiperparámetros" in md


def test_auto_tune_cli_wrapper_runs_with_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    from scripts import auto_tune

    bundle = dm.load_builtin("Iris", seed=0)
    payload = auto_tune.run_search(
        bundle,
        "IrisTest",
        max_trials=3,
        search_epochs=2,
        final_epochs=4,
        seed=0,
        out_dir=tmp_path,
    )
    assert payload["method"] == "successive_halving"
    assert payload["winner"]["retrained"] is True
    assert "accuracy" in payload["winner"]["test"]
    assert (tmp_path / "auto_tune_iristest.json").exists()
    (auto_tune.ROOT / "checkpoints" / "autotune_iristest_winner.pt").unlink(missing_ok=True)
