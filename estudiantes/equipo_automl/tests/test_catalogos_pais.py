"""Pruebas offline para buscador multi-catálogo, Banco Mundial, covariables y ranking por país."""

from __future__ import annotations

import json

import enriquecimiento
from enriquecimiento.fuentes import CacheDisco


def _fake_fetcher_factory(calls: list[str] | None = None):
    indicators_payload = [
        {"page": 1, "pages": 1, "total": 2},
        [
            {"id": "SH.STA.OB18.ZS", "name": "Prevalence of obesity, ages 18+ (%)", "sourceNote": "Obesity rate."},
            {"id": "NY.GDP.DEFL.ZS", "name": "GDP deflator (base year varies by country)", "sourceNote": "Price index."},
            {"id": "NY.GDP.PCAP.CD", "name": "GDP per capita (current US$)", "sourceNote": "GDP."},
        ],
    ]
    countries_payload = [
        {"page": 1, "pages": 1, "total": 3},
        [
            {"id": "WLD", "region": {"id": "NA", "value": "Aggregates"}},
            {"id": "MEX", "region": {"id": "LCN", "value": "Latin America & Caribbean"}},
            {"id": "JPN", "region": {"id": "EAS", "value": "East Asia & Pacific"}},
        ],
    ]
    ind_values = [
        {"page": 1, "pages": 1, "total": 3},
        [
            {"country": {"id": "WLD", "value": "World"}, "countryiso3code": "WLD", "date": "2020", "value": 15.0},
            {"country": {"id": "MEX", "value": "Mexico"}, "countryiso3code": "MEX", "date": "2020", "value": 28.9},
            {"country": {"id": "JPN", "value": "Japan"}, "countryiso3code": "JPN", "date": "2020", "value": 4.3},
            {"country": {"id": "MEX", "value": "Mexico"}, "countryiso3code": "MEX", "date": "2021", "value": 29.4},
            {"country": {"id": "JPN", "value": "Japan"}, "countryiso3code": "JPN", "date": "2021", "value": 4.5},
        ],
    ]
    gdp_values = [
        {"page": 1, "pages": 1, "total": 2},
        [
            {"country": {"id": "MEX", "value": "Mexico"}, "countryiso3code": "MEX", "date": "2020", "value": 8890.0},
            {"country": {"id": "JPN", "value": "Japan"}, "countryiso3code": "JPN", "date": "2020", "value": 40040.0},
        ],
    ]
    pop_values = [
        {"page": 1, "pages": 1, "total": 2},
        [
            {"country": {"id": "MEX", "value": "Mexico"}, "countryiso3code": "MEX", "date": "2020", "value": 126000000.0},
            {"country": {"id": "JPN", "value": "Japan"}, "countryiso3code": "JPN", "date": "2020", "value": 125800000.0},
        ],
    ]

    def fetcher(url: str, timeout: float):
        if calls is not None:
            calls.append(url)
        if "api.worldbank.org/v2/sources/2/indicators" in url:
            return 200, "application/json", json.dumps(indicators_payload)
        if "api.worldbank.org/v2/country?" in url:
            return 200, "application/json", json.dumps(countries_payload)
        if "indicator/SH.STA.OB18.ZS" in url:
            return 200, "application/json", json.dumps(ind_values)
        if "indicator/NY.GDP.PCAP.CD" in url:
            return 200, "application/json", json.dumps(gdp_values)
        if "indicator/SP.POP.TOTL" in url:
            return 200, "application/json", json.dumps(pop_values)
        if "ourworldindata.org/api/search" in url:
            return 200, "application/json", json.dumps({"results": [{"slug": "share-of-adults-defined-as-obese", "title": "Share of adults who are obese", "subtitle": "Share by country"}]})
        if "archive.ics.uci.edu/api/datasets/list" in url:
            return 200, "application/json", json.dumps({"data": [{"id": 544, "name": "Obesity Levels"}]})
        if "archive.ics.uci.edu/api/dataset?id=544" in url:
            return 200, "application/json", json.dumps({
                "data": {
                    "name": "Estimation of Obesity Levels",
                    "abstract": "Eating habits of individuals from the countries of Mexico, Peru and Colombia.",
                    "data_url": "https://archive.ics.uci.edu/static/public/544/data.csv",
                    "repository_url": "https://archive.ics.uci.edu/dataset/544",
                    "num_instances": 2111,
                    "num_features": 16,
                }
            })
        if "openml.org/api/v1/json/data/list" in url:
            return 200, "application/json", json.dumps({"data": {"dataset": [{"did": 37, "name": "diabetes", "quality": []}]}})
        if "huggingface.co/api/datasets" in url:
            return 200, "application/json", json.dumps([])
        return 404, "text/plain", "not found"

    return fetcher


def test_worldbank_descarga_filtra_agregados_y_agrega_covariables(tmp_path):
    cache = CacheDisco(cache_dir=tmp_path / "cache")
    fetcher = _fake_fetcher_factory()

    items = enriquecimiento.buscar_worldbank("obesidad por país", cache=cache, fetcher=fetcher)
    assert len(items) == 1 and items[0]["indicador"] == "SH.STA.OB18.ZS"
    assert items[0]["granularidad"] == "pais"
    assert items[0]["etiqueta"].startswith("[País/año]")

    df, target = enriquecimiento.descargar_dataset_web(items[0], cache=cache, fetcher=fetcher)
    assert target == "prevalence_of_obesity_ages_18"
    assert "WLD" not in set(df["Code"])  # agregado descartado
    assert {"MEX", "JPN"} == set(df["Code"])
    assert "pib_per_capita_usd" in df.columns and "poblacion" in df.columns


def test_ranking_consciente_de_granularidad_y_fuentes_individuales(tmp_path):
    calls: list[str] = []
    cache = CacheDisco(cache_dir=tmp_path / "cache")
    fetcher = _fake_fetcher_factory(calls)

    # Con "por país", OWID / Banco Mundial superan al dataset UCI de individuos (2111x16)
    res_pais = enriquecimiento.buscar_datasets_web(
        "obesidad por país",
        fuentes_sel=["uci", "owid", "worldbank"],
        cache=cache,
        fetcher=fetcher,
    )
    assert res_pais[0]["granularidad"] == "pais"
    assert res_pais[0]["fuente"] in ("Banco Mundial", "Oxford · OWID")
    uci_item = next(it for it in res_pais if it["fuente"] == "UCI (UC Irvine)")
    assert uci_item["granularidad"] == "registro"
    assert uci_item["etiqueta"].startswith("[Por registro]")

    # Sin "por país", UCI conserva su prioridad tabular
    res_ind = enriquecimiento.buscar_datasets_web(
        "obesidad",
        fuentes_sel=["uci", "owid"],
        cache=cache,
        fetcher=fetcher,
    )
    assert res_ind[0]["fuente"] == "UCI (UC Irvine)" and res_ind[0]["granularidad"] == "registro"

    # Selección individual: solo OpenML debe consultar openml.org
    calls.clear()
    res_oml = enriquecimiento.buscar_datasets_web(
        "diabetes", fuentes_sel=["openml"], cache=cache, fetcher=fetcher
    )
    assert res_oml and all(it["fuente"] == "OpenML" for it in res_oml)
    assert all("openml.org" in u for u in calls)


def test_app_buscador_checkbox_vacio_y_preview(monkeypatch):
    monkeypatch.setenv("AUTOML_ENGINE", "tests.fake_engine")
    import app

    payload, md, dd_upd, btn_upd = app.buscar_web_ui([], "obesidad por país")
    assert payload is None and "Elige al menos una fuente" in md
    assert dd_upd["visible"] is False and btn_upd["visible"] is False

    html_prev = app._web_preview_html(
        {
            "uci_1": {
                "titulo": "Obesity Levels",
                "url": "https://archive.ics.uci.edu/dataset/544",
                "fuente": "UCI (UC Irvine)",
                "granularidad": "registro",
                "descripcion": "Eating habits of individuals.",
                "filas": 2111,
                "columnas": 16,
            }
        },
        "uci_1",
        "obesidad por país",
    )
    assert "caso individual" in html_prev and "Pediste datos por país" in html_prev
