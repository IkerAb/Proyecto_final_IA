"""Pruebas 100 % offline para biblioteca persistente, búsqueda web de tablas, sensibilidad UI y tema."""

from __future__ import annotations

import json
import urllib.parse

import pandas as pd
import pytest

import busqueda
import data_manager as dm
import enriquecimiento
import metrics
import trainer_engine as engine
import ui_theme
from uso_red import biblioteca


def test_biblioteca_persistencia_carga_y_eliminacion(tmp_path, monkeypatch):
    bundle = dm.load_builtin("Iris", seed=42)
    bundle.report["dataset"] = "Iris"
    cfg = engine.TrainConfig(
        epochs=4,
        batch_size=16,
        hidden_layers=(16,),
        learning_rate=1e-2,
        patience=4,
        checkpoint_path=tmp_path / "iris.pt",
    )
    res = engine.train(bundle, cfg)
    bib_dir = tmp_path / "biblioteca"

    meta = biblioteca.guardar_modelo(bundle, res, engine=engine, origen="Auto-Train #1", directorio=bib_dir)
    assert meta["nombre"] == "Iris"
    assert meta["origen"] == "Auto-Train #1"

    items = biblioteca.listar_modelos(bib_dir)
    assert len(items) == 1
    df_bib = biblioteca.tabla_modelos(bib_dir)
    assert list(df_bib.columns) == biblioteca.BIBLIOTECA_COLUMNS and len(df_bib) == 1
    opts = biblioteca.opciones_dropdown(bib_dir)
    assert len(opts) == 1 and "Auto-Train #1" in opts[0][0]

    # Cargar sin tener bundle ni sesión previa, y verificar predicción válida
    pred = biblioteca.cargar_modelo(opts[0][1], engine=engine, directorio=bib_dir)
    out = pred.predecir(pred.ejemplo())
    assert out.clase in bundle.class_names

    # Cargar usando el wrapper _a_gradio (como hace la UI al pulsar Cargar/Eliminar)
    from uso_red import ui as uso_red_ui

    pred2 = uso_red_ui._a_gradio(biblioteca.cargar_modelo, opts[0][1], engine=engine, directorio=bib_dir)
    assert pred2.predecir(pred2.ejemplo()).clase in bundle.class_names

    # Reutilización de ficha precalculada evita re-evaluar Test al guardar
    llamadas = []
    monkeypatch.setattr(metrics, "evaluate_test", lambda *a, **k: llamadas.append(1) or {})
    meta_reuso = biblioteca.guardar_modelo(
        bundle, res, engine=engine, origen="Reuso", directorio=bib_dir, ficha=pred.ficha
    )
    assert llamadas == []
    assert meta_reuso["origen"] == "Reuso"
    assert meta_reuso["metrica_txt"] == meta["metrica_txt"]
    assert biblioteca.eliminar_modelo(meta_reuso["id"], directorio=bib_dir) is True

    # Seguridad: bloquear path traversal fuera de la biblioteca
    with pytest.raises(ValueError, match="no permitida"):
        biblioteca.cargar_modelo("../iris.pt", engine=engine, directorio=bib_dir)

    assert uso_red_ui._a_gradio(biblioteca.eliminar_modelo, opts[0][1], directorio=bib_dir) is True
    assert biblioteca.listar_modelos(bib_dir) == []


def test_buscar_tablas_web_wikipedia_y_url_publica(tmp_path):
    html_tabla = """
    <html><body>
      <h1>Paises ejemplo</h1>
      <table>
        <tr><th>Pais</th><th>PIB [1]</th><th>Poblacion</th></tr>
        <tr><td>Mexico</td><td>1800</td><td>128</td></tr>
        <tr><td>Chile</td><td>335</td><td>19</td></tr>
        <tr><td>Peru</td><td>268</td><td>34</td></tr>
      </table>
    </body></html>
    """

    def wiki_fetcher(url: str, timeout: float):
        if "list=search" in url:
            return 200, "application/json", json.dumps({"query": {"search": [{"title": "Economia ejemplo"}]}})
        title = urllib.parse.unquote(url.split("page=")[-1].split("&")[0])
        return 200, "application/json", json.dumps({"parse": {"title": title, "text": {"*": html_tabla}}})

    tablas_wiki = enriquecimiento.buscar_tablas_web("paises pib", modo="wikipedia", fetcher=wiki_fetcher)
    assert len(tablas_wiki) == 1
    assert tablas_wiki[0]["filas"] == 3
    assert "PIB" in tablas_wiki[0]["df"].columns

    csv_body = "ciudad,temp,lluvia\nCDMX,22,10\nMonterrey,30,4\nMerida,33,12\n"
    tablas_csv = enriquecimiento.buscar_tablas_web(
        "https://ejemplo.org/clima.csv",
        modo="url",
        fetcher=lambda u, t: (200, "text/csv", csv_body),
    )
    assert len(tablas_csv) == 1
    assert list(tablas_csv[0]["df"].columns) == ["ciudad", "temp", "lluvia"]


def test_sensitivity_from_table_y_pipeline_strip():
    df_trials = pd.DataFrame(
        {
            "intento": [1, 2, 3, 4],
            "ronda": [1, 1, 1, 2],
            "lr": [0.001, 0.01, 0.001, 0.01],
            "batch": [16, 16, 32, 32],
            "capas": ["16", "64, 32", "16", "64, 32"],
            "dropout": [0.0, 0.2, 0.1, 0.3],
            "L2": [0.0, 1e-4, 0.0, 1e-3],
            "batchnorm": ["no", "sí", "no", "sí"],
            "scheduler": ["none", "plateau", "none", "plateau"],
            "pesos": ["no", "no", "no", "no"],
            "épocas": [10, 10, 10, 10],
            "mejor época": [8, 9, 7, 10],
            "val loss": [0.80, 0.25, 0.70, 0.20],
            "val métrica": [0.6, 0.9, 0.7, 0.92],
            "segundos": [0.5, 0.6, 0.5, 0.6],
        }
    )
    sens = busqueda.sensitivity_from_table(df_trials)
    assert list(sens.columns) == busqueda.SENSITIVITY_COLUMNS
    assert not sens.empty

    llm_ok = ui_theme.render_llm_status({"servidor": True, "modelo_listo": True, "modelo": "qwen2.5:3b"})
    assert "Qwen local listo (qwen2.5:3b)" in llm_ok and "tip-pop" in llm_ok and ">i<" in llm_ok
    llm_off = ui_theme.render_llm_status({"servidor": False, "modelo_listo": False, "modelo": "qwen2.5:3b"}, compact=True)
    assert "modo básico sin LLM" in llm_off and "lp-chip--warn" in llm_off
    assert "dark" in ui_theme.DARK_HEAD
    assert ui_theme.PALETTE["code_fg"] in ui_theme.APP_CSS
    assert ui_theme.PALETTE["code_bg"] in ui_theme.APP_CSS
    assert ".prose code" in ui_theme.APP_CSS
    tip = ui_theme.render_section_tip("Datos <x>", "Ayuda & detalles")
    assert "&lt;x&gt;" in tip and "&amp;" in tip
    opt_tip = ui_theme.render_option_tip("Opciones <y>", "Detalle & ayuda")
    assert "tip-trigger" in opt_tip and ">i<" in opt_tip and "&lt;y&gt;" in opt_tip

    u_raw = ui_theme.step_bar_updates(raw={"name": "Iris"}, active_tab="datos")
    assert len(u_raw) == 5
    assert "Falta preparar" in u_raw[0]["value"] and "step-missing" in u_raw[0]["elem_classes"]
    assert "step-active" in u_raw[0]["elem_classes"]
    assert u_raw[1]["interactive"] is False and "step-locked" in u_raw[1]["elem_classes"]
    assert u_raw[2]["interactive"] is False and "step-locked" in u_raw[2]["elem_classes"]

    bundle = dm.load_builtin("Iris", seed=0)
    u_prep = ui_theme.step_bar_updates(raw={"name": "Iris"}, bundle=bundle, active_tab="datos")
    assert "step-done" in u_prep[0]["elem_classes"]
    assert u_prep[1]["interactive"] is True and "step-ready" in u_prep[1]["elem_classes"]
    assert u_prep[2]["interactive"] is False and "step-locked" in u_prep[2]["elem_classes"]

    u_eval = ui_theme.step_bar_updates(
        raw={"name": "Iris"},
        bundle=bundle,
        eval_res={"headline": ("accuracy", 0.95)},
        active_tab="test",
    )
    assert u_eval[2]["interactive"] is True and "step-done" in u_eval[2]["elem_classes"]
    assert "step-active" in u_eval[2]["elem_classes"]
    assert "accuracy 95.0%" in u_eval[2]["value"]

    assert metrics.format_metric("accuracy", 0.9617) == "96.2%"
    assert metrics.format_metric("top3_accuracy", 0.9952) == "99.5%"
    assert metrics.format_metric("rmse", 0.12345) == "0.1235"
    df_sum = metrics.summary_rows({"accuracy": 0.9617, "f1_macro": 0.9609, "n_test": 209}, "classification")
    assert df_sum.loc[df_sum["métrica"] == "accuracy", "valor"].iloc[0] == "96.2%"
    ent_bib = biblioteca._entrada_desde_ficha(
        {"metricas_test": {"principal": ["accuracy", 0.9617]}},
        "m.zip",
    )
    assert ent_bib["metrica_txt"] == "accuracy = 96.2%"

    hero = ui_theme.render_launchpad_hero(
        n_saved=3, n_runs=7, llm_estado={"servidor": True, "modelo_listo": True, "modelo": "qwen2.5:3b"}
    )
    assert "AutoML Harness" in hero and ">3<" in hero and ">7<" in hero and "qwen2.5:3b" in hero
    card = ui_theme.render_hub_card("FLUJO", "Entrenar <x>", "Desc & detalle", ["01 Datos"], "Ayuda")
    assert "Entrenar &lt;x&gt;" in card and "Desc &amp; detalle" in card and ">i<" in card
    sh_pend = ui_theme.render_stage_header("PASO 01", "Datos", "Ayuda")
    assert "SIN PREPARAR" in sh_pend and "split-rail--pending" in sh_pend
    sh_ready = ui_theme.render_stage_header(
        "PASO 03", "Test", "Ayuda", bundle=bundle, eval_res={"headline": ("accuracy", 0.95)}
    )
    assert "TRAIN" in sh_ready and "accuracy 95.0%" in sh_ready
    crumb = ui_theme.render_view_breadcrumb("BIBLIOTECA", "Modelos", "Sub")
    assert "BIBLIOTECA" in crumb and "Modelos" in crumb

    assert len(ui_theme.advertencias_preprocesamiento("none", 30, False)) == 3
    w_tr = ui_theme.advertencias_entrenamiento(bundle, 0.2, 8, 10, "256, 256", 0.6, 0.1, 20, True, True, True)
    assert len(w_tr) >= 5
    assert len(ui_theme.advertencias_autotrain(30, 80, 50, False)) >= 2


def test_app_web_search_y_build_demo_reshape(monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    csv_body = "item,x1,x2,y\na,1,2,0\nb,2,3,1\nc,3,4,0\nd,4,5,1\n"
    monkeypatch.setattr(enriquecimiento.fuentes, "_default_fetcher", lambda u, t: (200, "text/csv", csv_body))

    payload, status, dd_upd, btn_upd = app.buscar_web_ui("url", "https://ejemplo.org/datos.csv")
    assert payload and dd_upd["visible"] and btn_upd["visible"]
    raw, preview_upd, *_ = app.importar_tabla_web_ui(payload, dd_upd["value"])
    assert raw["kind"] == "tabular" and preview_upd["visible"]

    demo = app.build_demo()
    textos = {v for b in demo.blocks.values() if isinstance(v := getattr(b, "value", None), str)}
    labels = {getattr(b, "label", None) for b in demo.blocks.values() if getattr(b, "label", None)}
    assert "Entrenar nuevo modelo →" in textos
    assert "Abrir biblioteca de modelos →" in textos
    assert "Ejecutar Auto-Train" in textos
    assert "Entrenar" in textos
    assert "Cargar red guardada" in textos
    assert "Usar el modelo recién entrenado" in textos
    assert "Predecir el archivo" in textos
    assert {"Inicio", "1 · Datos", "2 · Entrenar", "3 · Test", "4 · Usar red", "Benchmarks"} <= labels
    assert "2b · Auto-Train" not in labels
    assert "benchmark_automl" in app.load_saved_benchmarks().lower() or "Iris" in app.load_saved_benchmarks()


def test_buscar_datasets_web_catalogos_y_descarga_perezosa(tmp_path, monkeypatch):
    q_en, toks = enriquecimiento.expandir_consulta_en("enfermedades por país")
    assert "disease" in toks and "country" in toks and "health" in q_en

    arff_txt = """
    % comentario
    @relation heart_test
    @attribute age numeric
    @attribute 'sex_code' {0,1}
    @attribute chol numeric
    @attribute class {0,1}
    @data
    63,1,233,0
    67,?,286,1
    51,0,220,0
    48,1,245,1
    """
    df_arff = enriquecimiento.parse_arff(arff_txt)
    assert list(df_arff.columns) == ["age", "sex_code", "chol", "class"]
    assert pd.isna(df_arff.loc[1, "sex_code"]) and len(df_arff) == 4

    def fake_fetcher(url: str, timeout: float):
        if "archive.ics.uci.edu/api/datasets/list" in url:
            return 200, "application/json", json.dumps({"data": [{"id": 45, "name": "Heart Disease"}]})
        if "archive.ics.uci.edu/api/dataset?id=45" in url:
            return 200, "application/json", json.dumps({
                "data": {
                    "name": "Heart Disease",
                    "repository_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
                    "data_url": "https://archive.ics.uci.edu/static/public/45/data.csv",
                    "num_instances": 303,
                    "num_features": 13,
                }
            })
        if "archive.ics.uci.edu/static/public/45/data.csv" in url:
            return 200, "text/csv", "age,sex,chol,target\n63,1,233,0\n67,0,286,1\n51,1,220,0\n"
        if "ourworldindata.org/api/search" in url:
            return 200, "application/json", json.dumps({"results": [{"slug": "heart-deaths", "title": "Heart deaths"}]})
        if "ourworldindata.org/grapher/heart-deaths.csv" in url:
            return 200, "text/csv", "Entity,Code,Year,Deaths\nMexico,MEX,2020,120\nChile,CHL,2020,80\nPeru,PER,2020,75\n"
        if "openml.org/api/v1/json/data/list/" in url:
            return 200, "application/json", json.dumps({
                "data": {"dataset": [{
                    "did": 37,
                    "name": "diabetes",
                    "quality": [
                        {"name": "NumberOfInstances", "value": "768.0"},
                        {"name": "NumberOfFeatures", "value": "9.0"},
                    ],
                }]}
            })
        if "openml.org/api/v1/json/data/37" in url:
            return 200, "application/json", json.dumps({
                "data_set_description": {
                    "id": "37",
                    "name": "diabetes",
                    "url": "https://www.openml.org/data/v1/download/37/diabetes.arff",
                    "default_target_attribute": "class",
                }
            })
        if "diabetes.arff" in url:
            return 200, "text/plain", arff_txt
        if "huggingface.co/api/datasets" in url:
            return 200, "application/json", json.dumps([
                {"id": "privado/cerrado", "gated": True, "private": False, "downloads": 99999},
                {"id": "org/open_disease", "gated": False, "private": False, "downloads": 420},
            ])
        if "datasets-server.huggingface.co/splits" in url:
            return 200, "application/json", json.dumps({"splits": [{"config": "default", "split": "train"}]})
        if "datasets-server.huggingface.co/rows" in url:
            return 200, "application/json", json.dumps({
                "rows": [
                    {"row": {"country": "Mexico", "rate": 12.1, "extra": {"nested": 1}}},
                    {"row": {"country": "Chile", "rate": 8.4, "extra": {"nested": 2}}},
                    {"row": {"country": "Peru", "rate": 9.0, "extra": {"nested": 3}}},
                ]
            })
        raise enriquecimiento.FuenteError(f"404 mock {url}")

    from enriquecimiento.fuentes import CacheDisco

    cache = CacheDisco(cache_dir=tmp_path / "cache")
    items = enriquecimiento.buscar_datasets_web(
        "enfermedades por país", modo="auto", limite_por_fuente=2, cache=cache, fetcher=fake_fetcher
    )
    fuentes_vistas = {it["fuente"] for it in items}
    assert {"UCI (UC Irvine)", "Oxford · OWID", "OpenML", "Hugging Face"} <= fuentes_vistas
    assert not any(it.get("dataset_id") == "privado/cerrado" for it in items)

    hf_item = next(it for it in items if it["fuente"] == "Hugging Face")
    df_hf, _ = enriquecimiento.descargar_dataset_web(hf_item, cache=cache, fetcher=fake_fetcher)
    assert list(df_hf.columns) == ["country", "rate"] and len(df_hf) == 3

    openml_item = next(it for it in items if it["fuente"] == "OpenML")
    df_oml, tgt_oml = enriquecimiento.descargar_dataset_web(openml_item, cache=cache, fetcher=fake_fetcher)
    assert tgt_oml == "class" and len(df_oml) == 4

    uci_item = next(it for it in items if it["fuente"] == "UCI (UC Irvine)")
    df_uci, _ = enriquecimiento.descargar_dataset_web(uci_item, cache=cache, fetcher=fake_fetcher)
    assert len(df_uci) == 3

    owid_item = next(it for it in items if it["fuente"] == "Oxford · OWID")
    df_owid, _ = enriquecimiento.descargar_dataset_web(owid_item, cache=cache, fetcher=fake_fetcher)
    assert "Deaths" in df_owid.columns

    # Flujo completo en app.buscar_web_ui -> app.importar_tabla_web_ui con OpenML + default target
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    monkeypatch.setattr(enriquecimiento.fuentes, "_default_fetcher", fake_fetcher)
    monkeypatch.setattr(
        enriquecimiento.catalogos.fuentes, "CacheDisco", lambda *a, **k: CacheDisco(cache_dir=tmp_path / "cache_ui")
    )
    payload, md, dd_upd, btn_upd = app.buscar_web_ui("openml", "diabetes")
    assert payload and dd_upd["visible"] and btn_upd["visible"] and "OpenML" in md
    raw, prev_upd, _gal, tgt_upd, *_ = app.importar_tabla_web_ui(payload, dd_upd["value"])
    assert raw["kind"] == "tabular" and prev_upd["visible"] and tgt_upd["value"] == "class"
