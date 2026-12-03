"""Chat del asistente (fase 2): contexto de sesión, propuestas validadas y aplicación. Sin Ollama."""

from __future__ import annotations

import gradio as gr
import pandas as pd
import pytest

import app
import data_manager as dm
from asistente import chat, decision
from asistente.chat import contexto_sesion, describir_propuesta, responder, validar_propuesta

COLS = ["folio", "edad", "presion", "seguimiento_alta", "reingreso"]


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")


@pytest.fixture
def iris_raw():
    spec = dm.BUILTIN_DATASETS["Iris"]
    return {"kind": "tabular", "path": str(spec["path"]), "name": "Iris"}


# ------------------------------ contexto ------------------------------


def test_contexto_sin_datos():
    assert contexto_sesion()["paso"].startswith("Todavía no hay datos")


def test_contexto_refleja_el_estado_de_la_app(iris_raw):
    df = dm.read_csv(iris_raw["path"])
    bundle = dm.prepare_tabular(df, "species")
    receta = {"acciones": [{"op": "excluir_columnas", "args": {"columnas": ["sepal_width"]},
                            "origen": "fuga:sepal_width", "motivo": ""}]}
    ctx = contexto_sesion(pestana="2 · Entrenamiento", raw=iris_raw, df=df, target="species",
                          task="classification", exclude=["sepal_width"], receta=receta, bundle=bundle,
                          prioridad={"prioridad": "equilibrio"})
    assert ctx["pestana_actual"] == "2 · Entrenamiento"
    assert ctx["dataset"]["filas"] == 150 and "species" in ctx["dataset"]["columnas"]
    assert ctx["configuracion"]["prioridad_de_negocio"] == {"prioridad": "equilibrio"}
    assert "solo se conoce después" in ctx["cambios_aceptados"][0]["por_que"]
    assert ctx["datos_preparados"]["entrenamiento"] == bundle.split.sizes()["train"]
    assert "entrenamiento" not in ctx  # todavía no hay modelo


def test_contexto_incluye_resultados_de_test():
    eval_res = {"headline": ("accuracy", 0.9333), "n_test": 15,
                "per_class": pd.DataFrame({"clase": ["a"], "precision": [1.0], "recall": [0.9], "f1": [0.95], "soporte": [5]})}
    ctx = contexto_sesion(raw={"kind": "tabular", "name": "x"}, eval_res=eval_res)
    assert ctx["resultado_en_prueba"]["valor"] == 0.9333
    assert ctx["resultado_en_prueba"]["por_clase"][0]["recall"] == 0.9


# ------------------------------ propuestas ------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"tipo": "ninguna"},
        {"tipo": "borrar_todo"},
        {"tipo": "elegir_objetivo", "columna": "no_existe"},
        {"tipo": "elegir_objetivo", "columna": "reingreso"},  # ya es el objetivo
        {"tipo": "excluir_columnas", "columnas": ["reingreso"]},  # nunca el objetivo
        {"tipo": "excluir_columnas", "columnas": ["seguimiento_alta"]},  # ya excluida
        {"tipo": "elegir_tarea", "tarea": "clustering"},
    ],
)
def test_propuestas_invalidas_se_descartan(raw):
    assert validar_propuesta(raw, COLS, "reingreso", ["seguimiento_alta"]) is None


def test_solo_se_proponen_columnas_nombradas_en_la_conversacion():
    raw = {"tipo": "excluir_columnas", "columnas": ["folio", "edad", "presion"]}
    p = validar_propuesta(raw, COLS, "reingreso", mencionado="no uses el folio, es el expediente")
    assert p["columnas"] == ["folio"]


def test_prioridad_la_elige_el_usuario_y_motivo_de_relleno_se_quita():
    p = validar_propuesta({"tipo": "fijar_prioridad", "motivo": "fijar_prioridad"}, COLS, "reingreso")
    assert p == {"tipo": "fijar_prioridad", "prioridad": None, "motivo": ""}
    assert "Elige la opción" in describir_propuesta(p)


# ------------------------------ respuestas ------------------------------


def test_sin_llm_orienta_sobre_el_siguiente_paso(iris_raw):
    ctx = contexto_sesion(raw=iris_raw, df=dm.read_csv(iris_raw["path"]), target="species")
    r = responder("¿qué hago ahora?", [], ctx, COLS)
    assert r["propuesta"] is None and r["llm"]["provider"] == "reglas"
    assert "Revisar con el asistente" in r["respuesta"] or "Preparar datos" in r["respuesta"]


def _fake(monkeypatch, salidas):
    """Respuestas sucesivas de Qwen: [respuesta, tipo, datos]."""
    monkeypatch.setattr(decision, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(decision, "ollama_healthy", lambda: True)
    it = iter(salidas)

    def llamar(*_a, **_k):
        out = next(it)
        if isinstance(out, Exception):
            raise out
        return out, "qwen-falso"

    monkeypatch.setattr(decision, "_llamar_ollama", llamar)


def test_respuesta_con_propuesta_validada(monkeypatch):
    _fake(monkeypatch, [
        {"respuesta": "Conviene predecir «reingreso»."},
        {"tipo": "elegir_objetivo"},
        {"columna": "reingreso", "motivo": "Es lo que quieres saber de cada paciente."},
    ])
    ctx = {"configuracion": {"objetivo": "folio"}}
    r = responder("quiero saber qué pacientes vuelven", [], ctx, COLS)
    assert r["propuesta"] == {"tipo": "elegir_objetivo", "columna": "reingreso",
                              "motivo": "Es lo que quieres saber de cada paciente."}
    assert "propuesta abajo" in r["respuesta"]


def test_numeros_inventados_se_marcan(monkeypatch):
    _fake(monkeypatch, [{"respuesta": "Tu modelo acierta el 99 % de las veces."}, {"tipo": "ninguna"}])
    r = responder("¿qué tan bueno es?", [], {"configuracion": {}}, COLS)
    assert "tómalos con cuidado" in r["respuesta"] and r["llm"]["numeros_no_verificados"]


def test_si_falla_la_propuesta_la_respuesta_llega_igual(monkeypatch):
    _fake(monkeypatch, [{"respuesta": "Hola."}, TimeoutError()])
    r = responder("hola", [], {"configuracion": {}}, COLS)
    assert r["respuesta"] == "Hola." and r["propuesta"] is None


# ------------------------------ aplicar en la app ------------------------------


def test_aplicar_objetivo_actualiza_la_pestana_y_reinicia_la_revision(iris_raw):
    out = app.chat_aplicar({"tipo": "elegir_objetivo", "columna": "petal_width"}, None, iris_raw, ["petal_width"], [])
    target_u, task_u, exclude_u, _prio, history, prop, _box, rev, receta, _panel = out
    assert target_u["value"] == "petal_width" and task_u["value"] == "regression"
    assert "petal_width" not in exclude_u["choices"] and exclude_u["value"] == []
    assert rev is None and receta is None and prop is None
    assert history[-1]["content"].startswith("✅")


def test_prioridad_exige_que_el_usuario_elija(iris_raw):
    with pytest.raises(gr.Error):
        app.chat_aplicar({"tipo": "fijar_prioridad", "prioridad": None}, None, iris_raw, [], [])
    out = app.chat_aplicar({"tipo": "fijar_prioridad", "prioridad": None}, "no_perder_casos", iris_raw, [], [])
    assert out[3]["prioridad"] == "no_perder_casos"


def test_prioridades_tienen_texto_llano():
    assert set(chat.PRIORIDADES) == {"no_perder_casos", "no_falsas_alarmas", "equilibrio"}


def test_prioridad_solo_si_el_mensaje_habla_de_errores(monkeypatch):
    _fake(monkeypatch, [{"respuesta": "Acertó todo."}, {"tipo": "fijar_prioridad"}])
    assert responder("¿qué tan bueno salió mi modelo?", [], {"configuracion": {}}, COLS)["propuesta"] is None
    _fake(monkeypatch, [{"respuesta": "Entendido."}, {"tipo": "fijar_prioridad"},
                        {"prioridad": "no_perder_casos", "motivo": "x"}])
    r = responder("es peor que se me escape un paciente", [], {"configuracion": {}}, COLS)
    assert r["propuesta"]["tipo"] == "fijar_prioridad"
    assert r["propuesta"]["prioridad"] == "no_perder_casos"  # llega preseleccionada; el usuario confirma
    assert "Entendí esto" in describir_propuesta(r["propuesta"])


def test_si_falla_la_sugerencia_de_prioridad_el_usuario_elige(monkeypatch):
    _fake(monkeypatch, [{"respuesta": "Entendido."}, {"tipo": "fijar_prioridad"}, TimeoutError()])
    r = responder("es peor dar una falsa alarma", [], {"configuracion": {}}, COLS)
    assert r["propuesta"] == {"tipo": "fijar_prioridad", "prioridad": None, "motivo": ""}


@pytest.mark.parametrize(
    ("columna", "texto", "esperado"),
    [
        ("species", "quiero predecir la especie de flor", True),
        ("reingreso", "qué pacientes REINGRESAN", True),
        ("petal_width", "el ancho del pétalo", True),
        ("folio", "no uses la edad", False),
        ("seguimiento_alta", "¿qué hago ahora?", False),
    ],
)
def test_columna_mencionada_en_espanol(columna, texto, esperado):
    assert chat.mencionada(columna, texto) is esperado
