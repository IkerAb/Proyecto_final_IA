"""Lectura con receta, separadores, Numbers, tope de tokens y saneo de lo que propone el LLM. Sin Ollama."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

import data_manager as dm
from intake import convert, gate, lectura, llm_client, transforms
from intake.gate import run_intake


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")


def _confirm_all(path: Path, first):
    answers = {**first.answers, "confirm_edits": "todas"}
    return run_intake(path, answers=answers)


# ------------------------------ separadores y CSV nativo ------------------------------


def test_csv_con_punto_y_coma_pasa_tal_cual_y_se_lee_bien(tmp_path: Path):
    path = tmp_path / "ventas.csv"
    path.write_text("region;edad;compro\nnorte;30;si\nsur;41;no\neste;25;si\n", encoding="utf-8")
    result = run_intake(path)
    assert result.status == "passthrough"
    assert list(dm.read_csv(result.resolved_path()).columns) == ["region", "edad", "compro"]


def test_coma_decimal_con_punto_y_coma_se_convierte_al_confirmar(tmp_path: Path):
    path = tmp_path / "medidas.csv"
    path.write_text("peso;altura;clase\n70,5;1,75;a\n82,1;1,80;b\n64,0;1,62;a\n", encoding="utf-8")
    first = run_intake(path)
    assert first.status == "needs_answer"
    assert {e.args["columns"][0] for e in first.proposed_edits if e.op == "replace_decimal_comma"} == {"peso", "altura"}
    done = _confirm_all(path, first)
    df = dm.read_csv(done.resolved_path())
    assert df["peso"].tolist() == [70.5, 82.1, 64.0] and df.shape == (3, 3)


def test_csv_con_titulo_se_lee_con_receta(tmp_path: Path):
    path = tmp_path / "reporte.csv"
    path.write_text("Reporte de clientes\nGenerado el 01/12\n\nregion;edad;renovo\nnorte;30;si\nsur;41;no\n", encoding="utf-8")
    first = run_intake(path)
    assert first.family == "texto" and first.status == "needs_answer"
    lectura_edit = next(e for e in first.proposed_edits if e.op == "read_text_table")
    assert lectura_edit.args["receta"]["saltar"] == 3 and "saltando 3" in lectura_edit.preview
    done = _confirm_all(path, first)
    assert done.status == "translated"
    assert list(dm.read_csv(done.resolved_path()).columns) == ["region", "edad", "renovo"]


def test_una_sola_columna_se_rechaza_con_motivo(tmp_path: Path):
    path = tmp_path / "una.csv"
    path.write_text("valor\n1\n2\n3\n", encoding="utf-8")
    result = run_intake(path)
    assert result.status == "rejected" and "una columna" in result.reason


# ------------------------------ Numbers y formatos sin lector ------------------------------


def _numbers(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Index/Document.iwa", b"\x00\x83binario")
        zf.writestr("Index/Tables/Tile-1.iwa", b"\x00")
    return path


def test_numbers_disfrazado_de_csv_se_explica(tmp_path: Path):
    result = run_intake(_numbers(tmp_path / "zoo.csv"))
    assert result.status == "rejected" and result.family == "numbers"
    assert "Numbers" in result.reason and "aunque termine en .csv" in result.reason
    assert "Exportar a → CSV" in result.reason


def test_numbers_con_su_extension(tmp_path: Path):
    result = run_intake(_numbers(tmp_path / "zoo.numbers"))
    assert result.status == "rejected" and "aunque" not in result.reason


# ------------------------------ formatos de texto nuevos ------------------------------


@pytest.mark.parametrize(
    ("nombre", "contenido", "formato", "columnas"),
    [
        ("clima.dat", "temp  hum  lluvia\n21.5  55  si\n19.0  60  no\n", "espacios", ["temp", "hum", "lluvia"]),
        ("tiendas.md", "# Tiendas\n\n| tienda | metros | ok |\n|---|---:|---|\n| T1 | 40 | si |\n| T2 | 90 | no |\n",
         "markdown", ["tienda", "metros", "ok"]),
        ("datos.prn", "producto     precio  stock\nart1          10.50     3\nart22        999.00    40\n",
         None, ["producto", "precio", "stock"]),
        ("raro.xyz", "a|b|clase\n1|2|x\n3|4|y\n", "delimitado", ["a", "b", "clase"]),
    ],
)
def test_textos_con_tabla(tmp_path: Path, nombre, contenido, formato, columnas):
    path = tmp_path / nombre
    path.write_text(contenido, encoding="utf-8")
    first = run_intake(path)
    assert first.family == "texto"
    receta = next(e for e in first.proposed_edits if e.op == "read_text_table").args["receta"]
    if formato:
        assert receta["formato"] == formato
    done = _confirm_all(path, first) if first.status == "needs_answer" else first
    assert done.status == "translated"
    assert list(dm.read_csv(done.resolved_path()).columns) == columnas


def test_zip_con_datos_y_names_toma_los_nombres(tmp_path: Path):
    path = tmp_path / "uci.zip"
    names = "1. Title: algo\n2. Source\n\n7. Attribute Information:\n   1. edad: años\n   2. peso\t\tkg\n   3. clase: a/b\n"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Index", "basura")
        zf.writestr("datos.data", "30,70.5,a\n41,82.0,b\n25,60.1,a\n")
        zf.writestr("datos.names", names)
    first = run_intake(path)
    assert first.family == "zip_tabular" and first.status == "needs_answer"
    done = _confirm_all(path, first)
    assert list(dm.read_csv(done.resolved_path()).columns) == ["edad", "peso", "clase"]


def test_sin_confirmar_la_lectura_no_se_usa(tmp_path: Path):
    path = tmp_path / "reporte.txt"
    path.write_text("Titulo\n\na;b;clase\n1;2;x\n3;4;y\n", encoding="utf-8")
    first = run_intake(path)
    declined = run_intake(path, answers={**first.answers, "confirm_edits": "ninguna"})
    assert declined.status == "rejected" and "No confirmaste cómo leer" in declined.reason


def test_zip_de_imagenes_sigue_siendo_imagenes(tmp_path: Path):
    path = tmp_path / "imgs.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for label in ("gato", "perro"):
            zf.writestr(f"{label}/1.png", b"png")
        zf.writestr("leeme.txt", "fotos")
    assert run_intake(path).family == "zip"


# ------------------------------ Qwen en la lectura (simulado) ------------------------------


def _fake_ollama(monkeypatch, salidas: list):
    """Respuestas sucesivas de Qwen para cada llamada a ``_chat``."""
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm_client, "ollama_healthy", lambda *a, **k: True)
    llamadas = []
    it = iter(salidas)

    def chat(system, user, schema, max_tokens):
        llamadas.append({"system": system, "user": user, "max_tokens": max_tokens})
        out = next(it)
        if isinstance(out, Exception):
            raise out
        return out, "qwen-falso"

    monkeypatch.setattr(llm_client, "_chat", chat)
    return llamadas


DECISION_VACIA = {"questions": [], "proposed_edits": [], "warnings": []}


def test_qwen_elige_la_lectura_y_se_reutiliza_al_confirmar(monkeypatch, tmp_path: Path):
    path = tmp_path / "productos.prn"
    path.write_text("producto     precio  stock\nart1          10.50     3\nart22        999.00    40\n", encoding="utf-8")
    receta_qwen = {"formato": "ancho_fijo", "separador": "ninguno", "primera_fila_es_encabezado": True,
                   "lineas_a_saltar": 0, "nombres_columnas": []}
    llamadas = _fake_ollama(monkeypatch, [receta_qwen, DECISION_VACIA, DECISION_VACIA])
    first = run_intake(path)
    edit = next(e for e in first.proposed_edits if e.op == "read_text_table")
    assert edit.args["receta"]["origen"] == "qwen" and edit.args["receta"]["formato"] == "ancho_fijo"
    assert first.llm["lectura"]["provider"] == "ollama"
    done = _confirm_all(path, first)
    assert done.status == "translated"
    # La segunda vuelta reutiliza la receta confirmada: no vuelve a pedirle la lectura a Qwen.
    assert sum("formatos de archivos" in c["system"] for c in llamadas) == 1


def test_receta_invalida_de_qwen_cae_a_reglas(monkeypatch, tmp_path: Path):
    path = tmp_path / "clima.dat"
    path.write_text("temp  hum  lluvia\n21.5  55  si\n19.0  60  no\n", encoding="utf-8")
    mala = {"formato": "delimitado", "separador": ",", "primera_fila_es_encabezado": True,
            "lineas_a_saltar": 0, "nombres_columnas": []}  # con «,» sale una sola columna
    _fake_ollama(monkeypatch, [mala, DECISION_VACIA])
    edit = next(e for e in run_intake(path).proposed_edits if e.op == "read_text_table")
    assert edit.args["receta"]["origen"] == "reglas" and edit.args["receta"]["formato"] == "espacios"


def test_qwen_nombra_columnas_desde_una_descripcion_en_prosa(monkeypatch, tmp_path: Path):
    path = tmp_path / "clientes.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("clientes.dat", "16;3004;basico;no\n3;250;premium;si\n")
        zf.writestr("LEEME.txt", "Sin títulos. Son: meses de antigüedad, gasto total, plan y si canceló.")
    sin_nombres = {"formato": "delimitado", "separador": ";", "primera_fila_es_encabezado": False,
                   "lineas_a_saltar": 0, "nombres_columnas": []}
    _fake_ollama(monkeypatch, [sin_nombres, {"nombres": ["Meses Antigüedad", "gasto_total", "plan", "canceló"]},
                               DECISION_VACIA])
    edit = next(e for e in run_intake(path).proposed_edits if e.op == "read_text_table")
    assert edit.args["receta"]["nombres"] == ["meses_antigüedad", "gasto_total", "plan", "canceló"]


def test_nombres_con_otro_numero_de_columnas_se_descartan(monkeypatch):
    _fake_ollama(monkeypatch, [{"nombres": ["a", "b"]}])
    nombres, meta = llm_client.propose_column_names("doc", [["1", "2", "3"]])
    assert nombres == [] and meta["descartados"]


# ------------------------------ tope de tokens y saneo ------------------------------


def test_cada_llamada_a_ollama_lleva_tope_de_tokens(monkeypatch):
    enviados = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        enviados.append(json.loads(req.data))
        return Resp(json.dumps({"message": {"content": "{}"}}).encode())

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", urlopen)
    llm_client._chat("s", "u", {"type": "object"}, 123)
    assert enviados[0]["options"]["num_predict"] == 123


def test_saneo_quita_preguntas_inventadas_y_ediciones_sin_sentido():
    summary = {"columns": ["temp", "clase"], "sheets": [],
               "sample_rows": [{"temp": "21,5", "clase": "a"}, {"temp": "19,0", "clase": "b"}]}
    decision = {
        "questions": [{"id": "context", "prompt": "¿Qué tipo de animal es este?"},
                      {"id": "sheet", "prompt": "¿Qué hoja?", "choices": []}],
        "proposed_edits": [
            {"id": "d", "op": "replace_decimal_comma", "args": {"columns": ["temp", "clase"]}, "requires_confirm": False},
            {"id": "h", "op": "set_header_row", "args": {"row": 0}},
            {"id": "r", "op": "rename_columns", "args": {"mapping": {"temp": "temp"}}},
            {"id": "l", "op": "read_text_table", "args": {}},
        ],
        "warnings": [],
    }
    out = llm_client._sanitize_decision(decision, summary)
    assert [q["id"] for q in out["questions"]] == ["sheet"]
    assert len(out["proposed_edits"]) == 1
    edit = out["proposed_edits"][0]
    assert edit["args"]["columns"] == ["temp"] and edit["requires_confirm"] is True
    assert edit["preview"] == "Convertir comas decimales en «temp»"


# ------------------------------ lector ------------------------------


def test_lectura_tipa_y_marca_vacios():
    df = lectura.leer("a;b;c\n1;2,5;?\n3; 4 ;NA\n", lectura.Receta(separador=";"))
    assert df.schema["a"] == pl.Int64 and df["b"].to_list() == ["2,5", "4"] and df["c"].null_count() == 2


def test_receta_fuera_de_opciones_se_rechaza():
    with pytest.raises(ValueError):
        lectura.Receta.from_dict({"formato": "html"})
    with pytest.raises(ValueError):
        lectura.Receta.from_dict({"formato": "delimitado", "separador": "#"})
    with pytest.raises(ValueError):
        lectura.Receta.from_dict({"saltar": 99})


def test_intake_no_usa_pandas():
    import inspect

    for mod in (convert, gate, lectura, llm_client, transforms):
        assert "import pandas" not in inspect.getsource(mod)


def test_zip_anidado_multitabla_tipo_uci_student_performance(tmp_path: Path):
    import io
    import zipfile

    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", zipfile.ZIP_DEFLATED) as z_in:
        z_in.writestr(
            "student-por.csv",
            'school;sex;age;G3\n"GP";"F";18;11\n"GP";"M";17;12\n"MS";"F";16;14\n',
        )
        z_in.writestr(
            "student-mat.csv",
            'school;sex;age;G3\n"GP";"F";18;6\n"GP";"M";17;8\n',
        )
        z_in.writestr(
            "student.txt",
            "# Attributes for both student-mat.csv and student-por.csv:\n1 school - student's school\n2 sex - sex\n",
        )
        z_in.writestr("student-merge.R", 'd1=read.table("student-mat.csv",sep=";",header=TRUE)\n')

    outer = tmp_path / "student+performance.zip"
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as z_out:
        z_out.writestr(".student.zip_old", inner_buf.getvalue())
        z_out.writestr("student.zip", inner_buf.getvalue())

    first = gate.run_intake(outer)
    assert first.family == "zip_tabular"
    assert first.status == "needs_answer"
    sheet_q = next((q for q in first.questions if q.id == "sheet"), None)
    assert sheet_q is not None
    assert sheet_q.choices == ["student.zip::student-por.csv", "student.zip::student-mat.csv"]

    done = gate.run_intake(outer, answers={"sheet": "student.zip::student-mat.csv"})
    assert done.status == "translated"
    assert done.output_kind == "tabular"
    resolved = done.resolved_path()
    assert resolved is not None and resolved.is_file()
    df = pl.read_csv(resolved)
    assert df.columns == ["school", "sex", "age", "G3"]
    assert df.height == 2


def test_zip_sin_tablas_ni_imagenes_se_rechaza_con_mensaje_claro(tmp_path: Path, monkeypatch):
    import zipfile
    import gradio as gr

    bad_zip = tmp_path / "vacio_o_codigo.zip"
    with zipfile.ZipFile(bad_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("script.R", "x <- 1\n")

    res = gate.run_intake(bad_zip)
    assert res.status == "rejected"
    assert res.reason and ("imagen" in res.reason.lower() or "tabla" in res.reason.lower())

    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    with pytest.raises(gr.Error):
        app.load_source(app.SOURCE_UPLOAD, "Iris", str(bad_zip))
