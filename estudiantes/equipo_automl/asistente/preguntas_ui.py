"""Caja «💬 Pregúntale a tu modelo» dentro de «Usar el modelo» (pestaña 4).

``uso_red.ui.construir`` la llama con el estado del predictor (parámetro ``extra``). La lógica
está en :mod:`asistente.preguntas_red`; aquí solo están los componentes y el estado del caso.
"""

from __future__ import annotations

from typing import Any

import gradio as gr

import pandas as pd

import ui_theme
from asistente import significados
from asistente.preguntas_red import _fmt, responder, saludo
from uso_red.ui import _bib_dir

COLUMNAS_TABLA = ["dato", "valores", "qué significa"]

CASO_VACIO: dict[str, Any] = {"caso": {}, "modelo": None}


def describir_caso(caso: dict[str, Any]) -> str:
    if not caso:
        return "_Caso actual: vacío._"
    return "_Caso actual: " + ", ".join(f"{k} = {_fmt(v)}" for k, v in caso.items()) + "._"


def enviar(mensaje: str, historial: list[dict[str, Any]] | None, estado: dict[str, Any] | None,
           predictor: Any) -> tuple[list[dict[str, Any]], str, dict[str, Any], str]:
    """Una vuelta de la conversación. Si cambió el modelo cargado, empieza un caso nuevo."""
    mensaje = (mensaje or "").strip()
    historial = list(historial or [])
    estado = dict(estado or CASO_VACIO)
    if not mensaje:
        return historial, "", estado, describir_caso(estado["caso"])
    if estado.get("modelo") != id(predictor):
        if estado.get("modelo") is not None:
            historial.append({"role": "assistant", "content": "_Cargaste otro modelo: empiezo un caso nuevo._"})
        estado = {"caso": {}, "modelo": id(predictor)}
    r = responder(mensaje, predictor, estado["caso"], historial)
    historial += [{"role": "user", "content": mensaje}, {"role": "assistant", "content": r["respuesta"]}]
    estado = {"caso": r["caso"], "modelo": id(predictor)}
    return historial, "", estado, describir_caso(r["caso"])


def tabla_significados(predictor: Any, nuevos: dict[str, str] | None = None) -> pd.DataFrame:
    """Una fila por dato del modelo; ``nuevos`` pisa lo que ya hubiera."""
    filas = []
    if predictor is not None and predictor.tipo == "tabular":
        for e in predictor.esquema()["entradas"]:
            if e["tipo"] == "categoria":
                valores = ", ".join(e["categorias"][:6]) + ("…" if len(e["categorias"]) > 6 else "")
            else:
                valores = f"{_fmt(e['min'])} a {_fmt(e['max'])}" if "min" in e else e["tipo"]
            texto = (nuevos or {}).get(e["nombre"]) or e.get("descripcion", "")
            filas.append([e["nombre"], valores, texto])
    return pd.DataFrame(filas, columns=COLUMNAS_TABLA)


def _de_tabla(tabla: pd.DataFrame) -> dict[str, str]:
    return {str(f["dato"]): str(f["qué significa"] or "") for f in tabla.to_dict("records")}


def leer_documentacion(documentacion: str, tabla: pd.DataFrame, predictor: Any) -> tuple[pd.DataFrame, str]:
    if predictor is None or predictor.tipo != "tabular":
        raise gr.Error("Carga primero un modelo de datos tabulares.")
    if not (documentacion or "").strip():
        raise gr.Error("Pega primero la documentación del dataset (o escribe los significados en la tabla).")
    escritos = _de_tabla(tabla)
    hallados = significados.desde_documentacion(documentacion, list(escritos))
    juntos = {c: hallados.get(c) or t for c, t in escritos.items()}
    faltan = sum(1 for t in juntos.values() if not t)
    nota = f"Encontré {len(hallados)} significado(s). Revísalos y pulsa «Guardar significados»."
    if faltan:
        nota += f" Quedan {faltan} sin describir: escríbelos en la tabla si su nombre no se entiende."
    return tabla_significados(predictor, juntos), nota


def guardar_significados(tabla: pd.DataFrame, predictor: Any) -> str:
    if predictor is None or predictor.tipo != "tabular":
        raise gr.Error("Carga primero un modelo de datos tabulares.")
    escritos = _de_tabla(tabla)
    ruta = significados.guardar(predictor, escritos, _bib_dir())
    n = sum(1 for t in escritos.values() if t.strip())
    destino = f"en la biblioteca (`{ruta.name}`)" if ruta else "solo para esta sesión"
    return f"Guardé {n} significado(s) {destino}."


def construir(predictor_state: gr.State) -> tuple:
    """Crea la caja y devuelve ``(fn, entradas, salidas)`` para refrescarla al cargar un modelo."""
    estado = gr.State(dict(CASO_VACIO))
    with gr.Accordion("Pregúntale a tu modelo (chat en lenguaje natural)", open=False, elem_classes=["compact-accordion"]):
        gr.HTML(
            ui_theme.render_section_tip(
                "Pregúntale a tu modelo",
                "Escribe un caso con tus palabras. Qwen extrae las columnas, la red PyTorch predice y "
                "luego se explica el resultado. Puedes seguir con «¿y si…?» para cambiar un dato.",
            ),
            elem_classes=["tip-host"],
            padding=False,
        )
        chat = gr.Chatbot(value=[{"role": "assistant", "content": saludo(None)}], type="messages", height=280,
                          show_label=False)
        with gr.Row():
            caja = gr.Textbox(placeholder="Ej.: una flor con pétalo de 5 cm de largo, ¿qué especie es?",
                              show_label=False, scale=5, lines=1)
            boton = gr.Button("Preguntar", variant="primary", scale=1)
        with gr.Row():
            caso_md = gr.Markdown(describir_caso({}))
            nuevo = gr.Button("Empezar otro caso", size="sm", scale=0)

    with gr.Accordion("Qué significa cada dato (ayuda al chat a entenderte)", open=False,
                      elem_classes=["compact-accordion"]):
        gr.Markdown(
            "Si las columnas tienen nombres en clave, di qué es cada una. Puedes escribirlo en la tabla o pegar "
            "la documentación del dataset (por ejemplo, una línea `columna: significado` por dato)."
        )
        documentacion = gr.Textbox(label="Documentación del dataset (opcional)", lines=4, max_lines=12)
        leer_btn = gr.Button("Leer la documentación")
        tabla = gr.Dataframe(tabla_significados(None), headers=COLUMNAS_TABLA, interactive=True, wrap=True,
                             col_count=(3, "fixed"), static_columns=[0, 1])
        guardar_btn = gr.Button("Guardar significados", variant="primary")
        nota = gr.Markdown()
    leer_btn.click(leer_documentacion, [documentacion, tabla, predictor_state], [tabla, nota])
    guardar_btn.click(guardar_significados, [tabla, predictor_state], nota)

    entradas, salidas = [caja, chat, estado, predictor_state], [chat, caja, estado, caso_md]
    boton.click(enviar, entradas, salidas)
    caja.submit(enviar, entradas, salidas)
    reiniciar = (
        lambda p: ([{"role": "assistant", "content": saludo(p)}], {"caso": {}, "modelo": id(p) if p else None},
                   describir_caso({}))
    )
    nuevo.click(reiniciar, predictor_state, [chat, estado, caso_md])
    al_cargar = lambda p: (*reiniciar(p), tabla_significados(p), "", "")
    return al_cargar, predictor_state, [chat, estado, caso_md, tabla, documentacion, nota]
