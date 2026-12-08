"""Caja «💬 Pregúntale a tu modelo» dentro de «Usar el modelo» (pestaña 4).

``uso_red.ui.construir`` la llama con el estado del predictor (parámetro ``extra``). La lógica
está en :mod:`asistente.preguntas_red`; aquí solo están los componentes y el estado del caso.
"""

from __future__ import annotations

from typing import Any

import gradio as gr

import ui_theme
from asistente.preguntas_red import _fmt, responder, saludo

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

    entradas, salidas = [caja, chat, estado, predictor_state], [chat, caja, estado, caso_md]
    boton.click(enviar, entradas, salidas)
    caja.submit(enviar, entradas, salidas)
    reiniciar = (
        lambda p: ([{"role": "assistant", "content": saludo(p)}], {"caso": {}, "modelo": id(p) if p else None},
                   describir_caso({}))
    )
    nuevo.click(reiniciar, predictor_state, [chat, estado, caso_md])
    return reiniciar, predictor_state, [chat, estado, caso_md]
