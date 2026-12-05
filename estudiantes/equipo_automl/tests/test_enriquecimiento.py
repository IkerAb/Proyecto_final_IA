"""Pruebas 100 % offline del paquete ``enriquecimiento`` y su integración con CLI y ``app.py``."""

from __future__ import annotations

import json
import urllib.parse

import pandas as pd
import pytest

import data_manager as dm
import enriquecimiento
from enriquecimiento import diagnostico, extractor, fuentes, pipeline


def test_diagnostico_suficiente_en_iris_no_propone_ruido():
    iris = dm.read_csv(dm.BUILTIN_DATASETS["Iris"]["path"])
    plan = enriquecimiento.diagnosticar_enriquecimiento(iris, target="species")
    assert plan.modo == "suficiente"
    assert plan.necesita_enriquecimiento is False
    assert plan.propuestas == []


def test_diagnostico_mejorar_train_propone_relevantes_y_rechaza_fuga_target():
    df = pd.DataFrame(
        {
            "pelicula": ["Avatar", "Titanic", "Inception", "Matrix", "Dune"],
            "fecha_estreno": ["2009-12-18", "1997-12-19", "2010-07-16", "1999-03-31", "2021-10-22"],
            "taquilla": [2923.0, 2264.0, 836.0, 467.0, 407.0],
        }
    )
    plan = enriquecimiento.diagnosticar_enriquecimiento(df, target="taquilla")
    assert plan.modo == "mejorar_train"
    assert plan.necesita_enriquecimiento is True
    assert plan.columna_llave_sugerida == "pelicula"
    assert plan.tipo_entidad_sugerido == "pelicula"
    nombres = {p.nombre_columna for p in plan.propuestas}
    assert "ext_presupuesto_usd" in nombres
    assert "ext_recaudacion_usd" not in nombres  # nunca propone fuga hacia target='taquilla'
    assert all(p.score_relevancia >= enriquecimiento.MIN_RELEVANCIA for p in plan.propuestas)
    # Si una pregunta o candidato intenta buscar un sinónimo directo del target, debe rechazarse por fuga
    plan_fuga = enriquecimiento.diagnosticar_enriquecimiento(
        df, target="taquilla", pregunta="¿cuál fue la recaudación total de cada película?"
    )
    assert any(r["columna"] == "ext_recaudacion_usd" and "fuga" in r["motivo"] for r in plan_fuga.rechazadas)
    # También verifica que el filtro rechaza candidatas de baja relevancia
    debil = diagnostico.PropuestaVariable(
        nombre_columna="ext_color_logo",
        descripcion="Color parecido al nombre",
        columna_llave="pelicula",
        tipo_entidad="pelicula",
        tipo_dato="categorica",
        justificacion_relevancia="Coincide en nombre",
        score_relevancia=0.35,
    )
    aceptadas, rech, _ = diagnostico._filtrar_propuestas([debil], df, target="taquilla")
    assert aceptadas == []
    assert rech and "relevancia_insuficiente" in rech[0]["motivo"]


def test_diagnostico_responder_pregunta_distingue_cubierta_vs_faltante():
    df = pd.DataFrame(
        {
            "pais": ["Mexico", "Colombia", "Chile", "Peru", "Argentina"],
            "exportaciones": [500.0, 60.0, 95.0, 65.0, 88.0],
            "importaciones": [520.0, 62.0, 88.0, 52.0, 75.0],
            "tasa_interes": [10.5, 9.75, 5.5, 5.25, 32.0],
            "inflacion": [4.5, 5.2, 4.1, 2.5, 110.0],
            "riesgo": [1, 1, 0, 0, 1],
        }
    )
    cubierta = enriquecimiento.diagnosticar_enriquecimiento(
        df, target="riesgo", pregunta="¿cómo influye la inflación en el riesgo?"
    )
    assert cubierta.modo == "suficiente"
    assert cubierta.necesita_enriquecimiento is False
    assert cubierta.propuestas == []

    faltante = enriquecimiento.diagnosticar_enriquecimiento(
        df, target="riesgo", pregunta="¿cuál es la población de cada país?"
    )
    assert faltante.modo == "responder_pregunta"
    assert faltante.necesita_enriquecimiento is True
    assert [p.nombre_columna for p in faltante.propuestas] == ["ext_poblacion"]
    assert any("temporal" in a.lower() or "posterior" in a.lower() for a in faltante.avisos_fuga_temporal)


def test_desambiguacion_rechaza_homonimo_y_elige_entidad_correcta(tmp_path):
    prop = diagnostico.PropuestaVariable(
        nombre_columna="ext_presupuesto_usd",
        descripcion="Presupuesto de producción",
        columna_llave="pelicula",
        tipo_entidad="pelicula",
        tipo_dato="numerica",
        unidad="USD",
        justificacion_relevancia="Relación directa con escala de taquilla",
        score_relevancia=0.87,
        palabras_clave_busqueda=["presupuesto", "budget"],
    )

    def fake_fetcher(url: str, timeout: float):
        if "list=search" in url:
            if "Avatar" in urllib.parse.unquote(url):
                payload = {"query": {"search": [{"title": "Avatar (hinduismo)"}, {"title": "Avatar (película)"}]}}
            elif "Titanic" in urllib.parse.unquote(url):
                payload = {"query": {"search": [{"title": "Titanic (película de 1997)"}]}}
            else:
                payload = {"query": {"search": [{"title": "Mercurio (planeta)"}]}}
            return 200, "application/json", json.dumps(payload)

        title = urllib.parse.unquote(url.split("page=")[-1].split("&")[0])
        if "hinduismo" in title:
            html = "<html><body><h1>Avatar (hinduismo)</h1><p>En el hinduismo, un avatar es una deidad y reencarnación de Vishnu.</p></body></html>"
        elif "Avatar" in title:
            html = (
                "<html><body><h1>Avatar (película)</h1>"
                "<p>Avatar es una película de cine dirigida por James Cameron. Su presupuesto fue de 237 millones de dólares.</p>"
                "</body></html>"
            )
        elif "Titanic" in title:
            html = (
                "<html><body><h1>Titanic (película de 1997)</h1>"
                "<p>Titanic es una película estadounidense dirigida por James Cameron con un presupuesto de 200 millones de dólares.</p>"
                "</body></html>"
            )
        else:
            html = "<html><body><h1>Mercurio (planeta)</h1><p>Mercurio es el planeta del sistema solar más cercano al Sol.</p></body></html>"
        return 200, "application/json", json.dumps({"parse": {"title": title, "text": {"*": html}}})

    df = pd.DataFrame({"pelicula": ["Avatar", "Titanic", "Mercurio"]})
    res = pipeline.ejecutar_enriquecimiento(
        df,
        [prop],
        fuente="wikipedia",
        cache_dir=tmp_path / "cache",
        fetcher=fake_fetcher,
        min_cobertura=0.40,
    )
    assert len(res.columnas_agregadas) == 1
    assert res.df_enriquecido["ext_presupuesto_usd"].iloc[0] == pytest.approx(237_000_000.0)
    assert res.df_enriquecido["ext_presupuesto_usd"].iloc[1] == pytest.approx(200_000_000.0)
    assert pd.isna(res.df_enriquecido["ext_presupuesto_usd"].iloc[2])
    assert res.columnas_agregadas[0].rechazados_homonimo == 1


def test_extractor_rechaza_alucinacion_llm_sin_evidencia_y_acepta_anclado(monkeypatch):
    prop = diagnostico.PropuestaVariable(
        nombre_columna="ext_duracion_min",
        descripcion="Duración en minutos",
        columna_llave="pelicula",
        tipo_entidad="pelicula",
        tipo_dato="numerica",
        justificacion_relevancia="Afecta rotación de salas",
        score_relevancia=0.83,
    )
    doc = fuentes.DocumentoWeb(
        url="https://es.wikipedia.org/wiki/Avatar",
        titulo="Avatar",
        texto="Avatar es una película de ciencia ficción con duración de 162 minutos estrenada en 2009.",
    )
    monkeypatch.setattr(extractor, "resolve_provider", lambda: "ollama")
    monkeypatch.setattr(extractor, "ollama_healthy", lambda: True)

    # Caso 1: cita falsa + valor alucinado
    monkeypatch.setattr(
        extractor,
        "_chat",
        lambda *a, **k: (
            {"encontrado": True, "relevante": True, "valor": 999, "cita_exacta": "La película dura 999 minutos exactos"},
            "qwen2.5:7b",
        ),
    )
    bad1 = extractor.extraer_valor_verificado(doc, "Avatar", prop)
    assert bad1.estado == "rechazado_sin_evidencia" and bad1.valor is None

    # Caso 2: cita real del texto pero valor inventado
    monkeypatch.setattr(
        extractor,
        "_chat",
        lambda *a, **k: (
            {"encontrado": True, "relevante": True, "valor": 500, "cita_exacta": "con duración de 162 minutos estrenada en 2009"},
            "qwen2.5:7b",
        ),
    )
    bad2 = extractor.extraer_valor_verificado(doc, "Avatar", prop)
    assert bad2.estado == "rechazado_sin_evidencia" and bad2.valor is None

    # Caso 3: cita real y valor anclado
    monkeypatch.setattr(
        extractor,
        "_chat",
        lambda *a, **k: (
            {"encontrado": True, "relevante": True, "valor": 162, "cita_exacta": "con duración de 162 minutos estrenada en 2009"},
            "qwen2.5:7b",
        ),
    )
    ok = extractor.extraer_valor_verificado(doc, "Avatar", prop)
    assert ok.estado == "verificado" and ok.valor == pytest.approx(162.0)


def test_compuerta_calidad_rechaza_baja_cobertura_y_constante(tmp_path):
    prop_baja = diagnostico.PropuestaVariable(
        nombre_columna="ext_presupuesto_usd",
        descripcion="Presupuesto",
        columna_llave="pelicula",
        tipo_entidad="pelicula",
        tipo_dato="numerica",
        justificacion_relevancia="Relevante",
        score_relevancia=0.85,
    )
    prop_const = diagnostico.PropuestaVariable(
        nombre_columna="ext_genero",
        descripcion="Género",
        columna_llave="pelicula",
        tipo_entidad="pelicula",
        tipo_dato="categorica",
        justificacion_relevancia="Relevante",
        score_relevancia=0.80,
    )

    def fake_fetcher(url: str, timeout: float):
        if "list=search" in url:
            name = urllib.parse.unquote(url.split("srsearch=")[-1].split("&")[0]).split()[0]
            return 200, "application/json", json.dumps({"query": {"search": [{"title": f"{name} (película)"}]}})
        title = urllib.parse.unquote(url.split("page=")[-1].split("&")[0])
        # Todas tienen el mismo género "ciencia ficción" y solo 1 de 4 reporta presupuesto (25 % < 40 %)
        if "Uno" in title:
            html = "<html><body><h1>Uno (película)</h1><p>Es una película de ciencia ficción con presupuesto de 50 millones.</p></body></html>"
        else:
            html = f"<html><body><h1>{title}</h1><p>Es una película de ciencia ficción dirigida por alguien.</p></body></html>"
        return 200, "application/json", json.dumps({"parse": {"title": title, "text": {"*": html}}})

    df = pd.DataFrame({"pelicula": ["Uno", "Dos", "Tres", "Cuatro"]})
    res = pipeline.ejecutar_enriquecimiento(
        df,
        [prop_baja, prop_const],
        fuente="wikipedia",
        cache_dir=tmp_path / "cache",
        fetcher=fake_fetcher,
        min_cobertura=0.40,
    )
    assert res.columnas_agregadas == []
    motivos = {r.nombre_columna: r.motivo_rechazo for r in res.columnas_rechazadas}
    assert "cobertura_insuficiente" in motivos["ext_presupuesto_usd"]
    assert "columna_constante" in motivos["ext_genero"]
    assert list(res.df_enriquecido.columns) == ["pelicula"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://ejemplo.org/datos.csv",
        "http://localhost:11434/api/tags",
        "http://127.0.0.1:8080/admin",
        "http://192.168.1.5/internal",
        "http://169.254.169.254/latest/meta-data/",
        "https://servicio.local/tabla",
    ],
)
def test_ssrf_y_antibot_bloquean_urls_inseguras_o_captcha(bad_url):
    with pytest.raises(ValueError):
        fuentes.validar_url_publica(bad_url)

    with pytest.raises(enriquecimiento.FuenteBloqueadaError):
        fuentes.obtener_url_publica(
            "https://ejemplo.org/bloqueado",
            fetcher=lambda u, t: (403, "text/html", "Forbidden"),
        )
    with pytest.raises(enriquecimiento.FuenteBloqueadaError):
        fuentes.obtener_url_publica(
            "https://ejemplo.org/captcha",
            fetcher=lambda u, t: (200, "text/html", "<html><body>Please verify you are human <div class='g-recaptcha'></div></body></html>"),
        )


def test_url_publica_parsea_tabla_html_cachea_y_fusiona(tmp_path):
    html = """
    <html>
      <head><title>Países</title><style>.oculto{display:none;}</style><script>alert(1);</script></head>
      <body>
        <h1>Indicadores mundiales</h1>
        <table>
          <tr><th>País</th><th>Población</th><th>ColumnaIrrelevante</th></tr>
          <tr><td>Mexico</td><td>128,900,000</td><td>X1</td></tr>
          <tr><td>Chile</td><td>19,600,000</td><td>X2</td></tr>
          <tr><td>Peru</td><td>34,000,000</td><td>X3</td></tr>
        </table>
      </body>
    </html>
    """
    prop = diagnostico.PropuestaVariable(
        nombre_columna="ext_poblacion",
        descripcion="Población total",
        columna_llave="pais",
        tipo_entidad="pais",
        tipo_dato="numerica",
        justificacion_relevancia="Responde la pregunta sobre población",
        score_relevancia=0.88,
        palabras_clave_busqueda=["poblacion", "habitantes"],
    )
    df = pd.DataFrame({"pais": ["México", "Chile", "Perú"], "riesgo": [1, 0, 0]})
    cache_dir = tmp_path / "cache"

    res1 = pipeline.ejecutar_enriquecimiento(
        df,
        [prop],
        fuente="url_publica",
        url_publica="https://ejemplo.org/paises.html",
        target="riesgo",
        cache_dir=cache_dir,
        fetcher=lambda u, t: (200, "text/html", html),
    )
    assert res1.peticiones_red == 1
    assert "ext_poblacion" in res1.df_enriquecido.columns
    assert "ColumnaIrrelevante" not in res1.df_enriquecido.columns
    assert res1.df_enriquecido["ext_poblacion"].tolist() == [128_900_000.0, 19_600_000.0, 34_000_000.0]

    # Segunda llamada usa Caché en disco con 0 peticiones de red
    res2 = pipeline.ejecutar_enriquecimiento(
        df,
        [prop],
        fuente="url_publica",
        url_publica="https://ejemplo.org/paises.html",
        target="riesgo",
        cache_dir=cache_dir,
        fetcher=lambda u, t: pytest.fail("No debió llamar a la red si está en caché"),
    )
    assert res2.peticiones_red == 0
    assert res2.cache_hits >= 1


def test_cli_y_app_enriquecimiento_integracion(tmp_path, monkeypatch):
    csv_path = tmp_path / "paises.csv"
    pd.DataFrame(
        {
            "pais": ["Mexico", "Chile", "Peru"],
            "riesgo": [1, 0, 0],
        }
    ).to_csv(csv_path, index=False)

    from scripts import enriquecer_csv

    rc = enriquecer_csv.main(["--csv", str(csv_path), "--target", "riesgo", "--solo-diagnostico"])
    assert rc == 0

    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    monkeypatch.setattr(app, "_ENGINE", None)
    raw = {"kind": "tabular", "path": str(csv_path), "name": "paises.csv"}
    plan_dict, md, props_upd, btn_upd, status = app.diagnosticar_enriquecimiento_ui(
        raw, "riesgo", [], "¿cuál es la población de cada país?"
    )
    assert plan_dict["modo"] == "responder_pregunta"
    assert "ext_poblacion" in md and props_upd["visible"] and btn_upd["visible"]

    # Mock de Wikipedia dentro de fuentes para ejecutar desde app sin red
    html_wiki = """
    <html><body><table>
      <tr><th>País</th><th>Población</th></tr>
      <tr><td>Mexico</td><td>128900000</td></tr>
      <tr><td>Chile</td><td>19600000</td></tr>
      <tr><td>Peru</td><td>34000000</td></tr>
    </table></body></html>
    """
    monkeypatch.setattr(fuentes.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(fuentes, "_default_fetcher", lambda u, t: (200, "text/html", html_wiki))
    new_raw, preview_upd, tgt_upd, excl_upd, info, res_md, *_ = app.ejecutar_enriquecimiento_ui(
        raw, "riesgo", [], plan_dict, ["ext_poblacion"], "url_publica", "https://ejemplo.org/paises.html", 10
    )
    assert new_raw["name"].endswith("(enriquecido)")
    assert "3 filas × 3 columnas" in info
    assert "ext_poblacion" in excl_upd["choices"]
    assert "ext_poblacion" in res_md

    demo = app.build_demo()
    assert demo is not None
