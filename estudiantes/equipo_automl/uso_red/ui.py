"""Sección «Usar el modelo» de la pestaña 4 (fase B de usoRed).

Va en su propio módulo para que ``app.py`` solo tenga que llamar a :func:`construir` dentro de la
pestaña: la rama del LLM también modifica ``app.py`` y así casi no se pisan.

Qué ofrece:

* **Cargar un modelo**: el recién entrenado en esta sesión, o un ``.zip``/``.pt`` exportado antes.
* **Exportar** el modelo de la sesión como ``.zip`` (red + ficha) para usarlo otro día.
* **Una predicción**: formulario armado con la ficha (lista de opciones para las categorías,
  número con el rango de Train para las numéricas, fecha como texto) o una imagen.
* **Varias filas**: un CSV entra y sale con la predicción y los avisos de cada fila.
* **¿Qué pasaría si…?** (fase C): cambia un dato y compara, o recórrelo por todo su rango de Train
  y grafica cómo responde la red.

Las funciones sin ``gr.`` en la firma son puras y se prueban sin levantar la interfaz.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import gradio as gr
import pandas as pd

import data_manager as dm
import ui_theme
from uso_red import biblioteca, paquete
from uso_red.predictor import Prediccion, Predictor, _fmt

FILAS_VISTA = 200  # filas del resultado por lotes que se muestran en pantalla
CAMPOS_POR_FILA = 3
TAREAS = {"classification": "clasificación", "regression": "predicción de un número (regresión)"}
_TEMP_DIRS: list[Path] = []
_TEST_BIB_DIR: Path | None = None


def _bib_dir() -> Path:
    global _TEST_BIB_DIR
    if os.environ.get("PYTEST_CURRENT_TEST"):
        if _TEST_BIB_DIR is None:
            _TEST_BIB_DIR = Path(tempfile.mkdtemp(prefix="automl_bib_test_"))
            _TEMP_DIRS.append(_TEST_BIB_DIR)
        return _TEST_BIB_DIR
    return biblioteca.DEFAULT_BIBLIOTECA_DIR


def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


# ---------------------------------------------------------------------------
# Lógica (sin componentes)
# ---------------------------------------------------------------------------


def describir(predictor: Predictor | None) -> str:
    """Ficha del modelo en lenguaje llano."""
    if predictor is None:
        return "Ningún modelo cargado. Usa el recién entrenado o abre uno exportado."
    f = predictor.ficha
    lineas = [f"**Modelo:** {f.get('nombre')} · {TAREAS.get(f['tarea'], f['tarea'])}"]
    if f.get("objetivo"):
        lineas.append(f"**Predice:** `{f['objetivo']}`")
    if f.get("clases"):
        clases = ", ".join(f["clases"][:12]) + ("…" if len(f["clases"]) > 12 else "")
        lineas.append(f"**Respuestas posibles:** {clases}")
    m = f.get("metricas_test")
    if m:
        nombre, valor = m["principal"]
        if nombre == "accuracy":
            lineas.append(f"**En Test acertó** el {valor:.1%} de {m['n_test']} ejemplos que nunca vio al entrenar.")
        else:
            lineas.append(f"**En Test** su error típico (RMSE) fue {_fmt(valor)} en {m['n_test']} ejemplos.")
    e = f.get("error_tipico")
    if e:
        lineas.append(f"8 de cada 10 predicciones en Test se equivocaron por menos de ±{_fmt(e['p80'])}.")
    if f.get("tipo") == "tabular":
        lineas.append(f"**Pide {len(f.get('entradas', []))} datos.**")
        if f.get("descartadas"):
            lineas.append(f"Columnas que ignora: {', '.join(f'`{c}`' for c in f['descartadas'])}.")
    elif f.get("imagen"):
        im = f["imagen"]
        lineas.append(f"**Pide una imagen**; se reduce a {im['tamano']}×{im['tamano']} en {'grises' if im['canales'] == 1 else 'color'}.")
    lineas += [f"Aviso: {a.mensaje}" for a in predictor.avisos_modelo()]
    return "\n\n".join(lineas)


def usar_sesion(bundle: Any, result: Any, engine: Any = None) -> Predictor:
    """Construye un :class:`Predictor` listo para inferir a partir de la sesión entrenada."""
    if bundle is None or result is None:
        raise ValueError("Primero prepara los datos y entrena un modelo (pestañas 1 y 2).")
    return Predictor.desde_sesion(bundle, result.model, engine=engine)


def exportar_sesion(
    bundle: Any,
    result: Any,
    engine: Any = None,
    *,
    ficha: dict[str, Any] | None = None,
) -> Path:
    """Exporta el modelo de la sesión actual a un ``.zip`` temporal reutilizando ``ficha`` si se provee."""
    if bundle is None or result is None:
        raise ValueError("Primero prepara los datos y entrena un modelo (pestañas 1 y 2).")
    destino = Path(tempfile.mkdtemp(prefix="automl_modelo_"))
    _TEMP_DIRS.append(destino)
    return paquete.exportar(bundle, result.checkpoint_path, destino, model=result.model, engine=engine, ficha=ficha)


def predecir_valores(predictor: Predictor | None, valores: dict[str, Any]) -> Prediccion:
    """Ejecuta una predicción puntual para un diccionario de valores."""
    if predictor is None:
        raise ValueError("Carga un modelo primero.")
    return predictor.predecir(valores)


def probabilidades(pred: Prediccion) -> dict[str, float] | None:
    """Devuelve el diccionario de probabilidades de clase o ``None`` en regresión."""
    return dict(pred.probabilidades) if pred.probabilidades else None


def predecir_archivo(predictor: Predictor | None, ruta: str | Path | None) -> tuple[str, pd.DataFrame, Path]:
    """Lee el CSV, predice cada fila y devuelve ``(resumen, vista, ruta_del_csv_resultado)``."""
    if predictor is None:
        raise ValueError("Carga un modelo primero.")
    if predictor.tipo != "tabular":
        raise ValueError("Este modelo es de imágenes: la predicción por CSV solo aplica a modelos tabulares.")
    if not ruta:
        raise ValueError("Sube un archivo CSV.")
    df = dm.read_csv(ruta)
    pide = [e["nombre"] for e in predictor.esquema()["entradas"]]
    traidas = {predictor._buscar(c) for c in df.columns} - {None}
    faltan = [c for c in pide if c not in traidas]
    if len(faltan) == len(pide):
        raise ValueError(f"El archivo no trae ninguna de las columnas que pide el modelo: {', '.join(pide)}.")

    tabla = predictor.tabla_lote(df)
    nuevas = [c for c in tabla.columns if c not in df.columns]
    lote_dir = Path(tempfile.mkdtemp(prefix="automl_lote_"))
    _TEMP_DIRS.append(lote_dir)
    salida = lote_dir / f"predicciones_{Path(ruta).stem}_{datetime.now():%H%M%S}.csv"
    tabla.to_csv(salida, index=False)

    pred_col, avisos_col = nuevas[0], nuevas[-1]
    lineas = [f"**{len(tabla)} filas predichas.**"]
    if predictor.tarea == "classification":
        conteo = tabla[pred_col].value_counts()
        lineas.append("Resultado: " + ", ".join(f"{clase} {n} ({n / len(tabla):.0%})" for clase, n in conteo.items()))
    else:
        v = tabla[pred_col]
        lineas.append(f"Predicción promedio {_fmt(v.mean())} (de {_fmt(v.min())} a {_fmt(v.max())}).")
    con_avisos = int((tabla[avisos_col] != "").sum())
    if con_avisos:
        lineas.append(f"Aviso: {con_avisos} filas traen avisos (columna `{avisos_col}`).")
    if faltan:
        lineas.append(f"Aviso: El archivo no trae {', '.join(f'`{c}`' for c in faltan)}: se usó el valor típico de Train.")
    vista = tabla[nuevas + list(df.columns)].head(FILAS_VISTA)
    return "\n\n".join(lineas), vista, salida


NOTA_CAUSA = (
    "*Esto muestra cómo reacciona el modelo dejando fijo el resto de la fila; "
    "no prueba que en la realidad pase lo mismo.*"
)


def pista(predictor: Predictor | None, columna: str | None) -> str:
    """Qué tipo de valor admite ``columna``, para el campo «Nuevo valor»."""
    if predictor is None or not columna:
        return ""
    e = predictor.esquema()
    e = next((x for x in e["entradas"] if x["nombre"] == columna), None)
    if e is None:
        return ""
    if e["tipo"] == "categoria":
        return "Una de: " + ", ".join(e["categorias"][:10]) + ("…" if len(e["categorias"]) > 10 else "")
    if e["tipo"] == "fecha":
        return "Fecha aaaa-mm-dd" + (f" (Train: {e['anio_min']} a {e['anio_max']})" if "anio_min" in e else "")
    return f"Un número (Train: {_fmt(e['min'])} a {_fmt(e['max'])})" if "min" in e else "Un número"


def comparar(predictor: Predictor | None, valores: dict[str, Any], columna: str | None, nuevo: Any) -> str:
    """Compara la predicción al modificar una sola columna respecto a la fila actual."""
    if predictor is None:
        raise ValueError("Carga un modelo primero.")
    if not columna:
        raise ValueError("Elige qué dato cambiar.")
    if nuevo is None or str(nuevo).strip() == "":
        raise ValueError(f"Escribe el nuevo valor de «{columna}».")
    return predictor.que_pasaria_si(valores, columna, nuevo).resumen() + "\n\n" + NOTA_CAUSA


def barrer(predictor: Predictor | None, valores: dict[str, Any], columna: str | None) -> tuple[str, pd.DataFrame, bool]:
    """``(resumen, datos_largos, es_categorica)``; los datos tienen columnas ``valor``, ``serie`` y ``y``."""
    if predictor is None:
        raise ValueError("Carga un modelo primero.")
    if not columna:
        raise ValueError("Elige qué dato recorrer.")
    tabla = predictor.barrido(valores, columna)
    categorica = not pd.api.types.is_numeric_dtype(tabla["valor"])
    if predictor.tarea == "classification":
        series = list(predictor.clases or [])
        nombres = {c: c for c in series}
    else:
        series = ["prediccion"] if categorica else ["prediccion", "rango_min", "rango_max"]
        nombres = {"prediccion": "predicción", "rango_min": "rango mínimo", "rango_max": "rango máximo"}
    largo = tabla.melt(id_vars="valor", value_vars=series, var_name="serie", value_name="y")
    largo["serie"] = largo["serie"].map(nombres)
    resumen = predictor.resumir_barrido(tabla, columna)
    actual = tabla.loc[tabla["actual"], "valor"]
    if len(actual):
        resumen += f" (Tu fila tiene «{columna}» ≈ {_fmt(actual.iloc[0]) if not categorica else actual.iloc[0]}.)"
    return resumen + "\n\n" + NOTA_CAUSA, largo, categorica


# ---------------------------------------------------------------------------
# Componentes
# ---------------------------------------------------------------------------


def _campo(e: dict[str, Any], valor: Any) -> gr.components.Component:
    nombre = e["nombre"]
    if e["tipo"] == "categoria":
        return gr.Dropdown(choices=e["categorias"], value=valor, label=nombre, info=f"{len(e['categorias'])} opciones")
    if e["tipo"] == "fecha":
        info = f"Años en Train: {e['anio_min']} a {e['anio_max']}" if "anio_min" in e else "aaaa-mm-dd"
        return gr.Textbox(value=valor, label=nombre, placeholder="aaaa-mm-dd", info=info)
    info = f"En Train: {_fmt(e['min'])} a {_fmt(e['max'])}" if "min" in e else "Sin rango conocido"
    return gr.Number(value=valor, label=nombre, info=info, precision=0 if e.get("entero") else None)


def _a_gradio(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc


def _mostrar(pred: Prediccion) -> tuple[str, Any]:
    probs = probabilidades(pred)
    return pred.resumen(), gr.update(value=probs, visible=probs is not None)


def construir(
    bundle_state: gr.State,
    result_state: gr.State,
    engine: Callable[[], Any] | None = None,
    extra: Callable[[gr.State], Any] | None = None,
    *,
    return_sync: bool = False,
) -> gr.State | tuple[gr.State, Callable, list[Any], Any]:
    """Crea la sección dentro del ``gr.Tab`` abierto y conecta sus eventos. Devuelve el estado del predictor.

    ``extra(predictor_state)`` añade componentes justo después de la ficha (lo usa la rama del LLM para
    la caja de preguntas). Si devuelve ``(fn, entradas, salidas)``, se llama al cargar cada modelo.
    """
    motor = engine or (lambda: None)
    predictor_state = gr.State(None)

    def _bib_estado(nota: str = ""):
        bdir = _bib_dir()
        opts = biblioteca.opciones_dropdown(bdir)
        val = opts[0][1] if opts else None
        tabla = biblioteca.tabla_modelos(bdir)
        msg = nota or (
            f"Hay **{len(opts)}** red(es) guardada(s) en disco (`checkpoints/biblioteca/`)."
            if opts
            else "Aún no hay redes guardadas. Entrena una en la pestaña 2 o Auto-Train y se guardará aquí automáticamente."
        )
        return gr.update(choices=opts, value=val), tabla, msg

    with gr.Group():
        gr.HTML(
            ui_theme.render_section_tip(
                "Redes guardadas (persisten entre sesiones)",
                "Cada red entrenada se guarda automáticamente en checkpoints/biblioteca/. "
                "Puedes recargarla en cualquier sesión o tras reiniciar Docker sin reentrenar.",
            ),
            elem_classes=["tip-host"],
            padding=False,
        )
        gr.HTML(
            ui_theme.render_option_tip(
                "Biblioteca persistente",
                "Selecciona una red guardada en disco para cargarla sin volver a entrenar o eliminarla de la lista.",
            ),
            elem_classes=["tip-host"],
            padding=False,
        )
        bib_dd = gr.Dropdown(
            label="Redes guardadas",
            choices=[],
            value=None,
            interactive=True,
        )
        with gr.Row(elem_classes=["btn-row"]):
            bib_load_btn = gr.Button("Cargar red guardada", variant="primary")
            bib_refresh_btn = gr.Button("Actualizar lista")
            bib_del_btn = gr.Button("Eliminar guardada", variant="stop")
        bib_status = gr.Markdown()
        with gr.Accordion("Ver historial de redes guardadas", open=False, elem_classes=["compact-accordion"]):
            bib_table = gr.Dataframe(
                pd.DataFrame(columns=biblioteca.BIBLIOTECA_COLUMNS),
                label="Biblioteca persistente",
                interactive=False,
                wrap=True,
                elem_classes=["scroll-table"],
            )

    gr.HTML(
        ui_theme.render_section_tip(
            "Usar el modelo",
            "Carga la red recién entrenada o abre un paquete .zip/.pt para hacer predicciones individuales, "
            "simulaciones «¿Qué pasaría si…?» o predicciones por lotes en CSV.",
        ),
        elem_classes=["tip-host"],
        padding=False,
    )
    gr.HTML(
        ui_theme.render_option_tip(
            "Cargar o exportar",
            "Conecta el último modelo entrenado en esta sesión, o abre/descarga paquetes portables (.zip / .pt).",
        ),
        elem_classes=["tip-host"],
        padding=False,
    )
    sesion_btn = gr.Button("Usar el modelo recién entrenado", variant="primary")
    with gr.Accordion("Exportar o abrir paquete (.zip / .pt)", open=False, elem_classes=["compact-accordion"]):
        with gr.Row():
            with gr.Column(scale=1):
                exportar_btn = gr.Button("Exportar modelo (.zip)")
                paquete_file = gr.File(label="Modelo exportado", interactive=False, height=90)
            with gr.Column(scale=1):
                subir = gr.File(label="…o abre un modelo exportado (.zip o .pt)", file_types=[".zip", ".pt"], height=130)
    ficha_md = gr.Markdown(describir(None))
    gancho = extra(predictor_state) if extra else None

    with gr.Accordion("Una predicción y simulación «¿Qué pasaría si…?»", open=True, elem_classes=["compact-accordion"]):
        gr.HTML(
            ui_theme.render_option_tip(
                "Predicción y simulación",
                "Predecir calcula la salida para una fila; «¿Qué pasaría si…?» varía una entrada manteniendo "
                "el resto fijo.",
            ),
            elem_classes=["tip-host"],
            padding=False,
        )
        with gr.Row():
            with gr.Column(scale=3):
                @gr.render(inputs=predictor_state)
                def formulario(predictor: Predictor | None):
                    if predictor is None:
                        gr.Markdown("*El formulario aparece al cargar un modelo.*")
                        return
                    if predictor.tipo == "image":
                        imagen = gr.Image(type="filepath", label="Imagen", height=240)
                        boton = gr.Button("Predecir imagen", variant="primary")
                        boton.click(
                            lambda p, img: _mostrar(_a_gradio(_predecir_imagen, p, img)),
                            [predictor_state, imagen], [resultado_md, resultado_label],
                        )
                        return
                    entradas = predictor.esquema()["entradas"]
                    ejemplo = predictor.ejemplo()
                    nombres = [e["nombre"] for e in entradas]
                    campos = []
                    for i in range(0, len(entradas), CAMPOS_POR_FILA):
                        with gr.Row():
                            campos += [_campo(e, ejemplo.get(e["nombre"])) for e in entradas[i : i + CAMPOS_POR_FILA]]
                    boton = gr.Button("Predecir", variant="primary")
                    boton.click(
                        lambda p, *vals: _mostrar(_a_gradio(predecir_valores, p, dict(zip(nombres, vals)))),
                        [predictor_state, *campos], [resultado_md, resultado_label],
                    )

                    with gr.Accordion("¿Qué pasaría si…?", open=False, elem_classes=["compact-accordion"]):
                        gr.Markdown("Cambia **un** dato de la fila de arriba y mira cómo responde la red.")
                        with gr.Row():
                            columna_dd = gr.Dropdown(choices=nombres, value=nombres[0], label="Dato a cambiar")
                            nuevo_tb = gr.Textbox(label="Nuevo valor", placeholder=pista(predictor, nombres[0]))
                        with gr.Row():
                            comparar_btn = gr.Button("Comparar")
                            barrer_btn = gr.Button("Ver todo su rango")
                        gr.Markdown("*El resultado aparece a la derecha.*")

                    columna_dd.change(lambda p, c: gr.update(placeholder=pista(p, c), value=""), [predictor_state, columna_dd], nuevo_tb)
                    n = len(campos)
                    comparar_btn.click(
                        lambda p, *a: _a_gradio(comparar, p, dict(zip(nombres, a[:n])), a[n], a[n + 1]),
                        [predictor_state, *campos, columna_dd, nuevo_tb], que_md,
                    )

                    def _barrer(p, *a):
                        texto, datos, categorica = _a_gradio(barrer, p, dict(zip(nombres, a[:n])), a[n])
                        return (
                            texto,
                            gr.update(value=datos, visible=not categorica),
                            gr.update(value=datos, visible=categorica),
                        )

                    barrer_btn.click(_barrer, [predictor_state, *campos, columna_dd], [que_md, linea, barras])
            with gr.Column(scale=2):
                resultado_md = gr.Markdown()
                resultado_label = gr.Label(label="Probabilidades", num_top_classes=5, visible=False)
                # Fuera del render: las gráficas creadas dentro de gr.render no aparecen al hacerlas visibles.
                que_md = gr.Markdown()
                linea = gr.LinePlot(x="valor", y="y", color="serie", height=300, visible=False)
                barras = gr.BarPlot(x="valor", y="y", color="serie", height=300, visible=False)

    with gr.Accordion("Varias filas a la vez (CSV)", open=False, elem_classes=["compact-accordion"]):
        gr.Markdown("Sube un CSV con las mismas columnas que el dataset original (la columna objetivo puede venir o no).")
        csv_in = gr.File(label="CSV a predecir", file_types=[".csv", ".tsv", ".txt", ".data"], height=120)
        lote_btn = gr.Button("Predecir el archivo")
        lote_md = gr.Markdown()
        lote_tabla = gr.Dataframe(label=f"Primeras {FILAS_VISTA} filas", wrap=True, interactive=False)
        lote_file = gr.File(label="Resultado completo (CSV)", interactive=False, height=90)

    cargado = [predictor_state, ficha_md, resultado_md, resultado_label, que_md, linea, barras]

    def _cargar(predictor: Predictor):
        oculto = gr.update(value=None, visible=False)
        return predictor, describir(predictor), "", oculto, "", oculto, oculto

    def _cargar_desde_bib(archivo: str | None):
        pred = _a_gradio(biblioteca.cargar_modelo, archivo or "", engine=motor(), directorio=_bib_dir())
        return _cargar(pred)

    def _eliminar_de_bib(archivo: str | None):
        if not archivo:
            raise gr.Error("Elige primero una red guardada para eliminar.")
        _a_gradio(biblioteca.eliminar_modelo, archivo, directorio=_bib_dir())
        return _bib_estado("Red eliminada de la biblioteca.")

    eventos = [
        sesion_btn.click(lambda b, r: _cargar(_a_gradio(usar_sesion, b, r, motor())), [bundle_state, result_state], cargado),
        subir.upload(lambda f: _cargar(_a_gradio(Predictor.desde_paquete, f, None, motor())), subir, cargado),
        bib_load_btn.click(_cargar_desde_bib, [bib_dd], cargado),
    ]
    if gancho:
        for evento in eventos:
            evento.then(*gancho)
    bib_refresh_btn.click(lambda: _bib_estado(), None, [bib_dd, bib_table, bib_status])
    bib_del_btn.click(_eliminar_de_bib, [bib_dd], [bib_dd, bib_table, bib_status])
    exportar_btn.click(lambda b, r: str(_a_gradio(exportar_sesion, b, r, motor())), [bundle_state, result_state], paquete_file)
    lote_btn.click(
        lambda p, f: (lambda md, vista, ruta: (md, vista, str(ruta)))(*_a_gradio(predecir_archivo, p, f)),
        [predictor_state, csv_in], [lote_md, lote_tabla, lote_file],
    )
    if return_sync:
        sync_outputs = [*cargado, paquete_file, bib_dd, bib_table, bib_status]

        def sync_fn(bundle: Any, result: Any, hp: dict | None = None):
            if bundle is None or result is None:
                return (gr.skip(),) * len(sync_outputs)
            eng = motor()
            predictor = usar_sesion(bundle, result, eng)
            origen_txt = str((hp or {}).get("origen") or "manual")
            try:
                entrada = biblioteca.guardar_modelo(
                    bundle,
                    result,
                    engine=eng,
                    origen=origen_txt,
                    directorio=_bib_dir(),
                    ficha=predictor.ficha,
                )
                zip_path = Path(entrada["ruta_zip"])
                predictor.ruta = zip_path
                nota_bib = f"Red guardada automáticamente en biblioteca (`{zip_path.name}`)."
            except Exception:
                zip_path = exportar_sesion(bundle, result, eng, ficha=predictor.ficha)
                nota_bib = ""
            dd_upd, tbl_df, bib_msg = _bib_estado(nota_bib)
            return (*_cargar(predictor), str(zip_path), dd_upd, tbl_df, bib_msg)

        sync_fn.refresh_bib = (lambda: _bib_estado(), None, [bib_dd, bib_table, bib_status])
        return predictor_state, sync_fn, sync_outputs, gancho
    return predictor_state


def _predecir_imagen(predictor: Predictor | None, imagen: Any) -> Prediccion:
    if predictor is None:
        raise ValueError("Carga un modelo primero.")
    if imagen is None:
        raise ValueError("Sube una imagen.")
    return predictor.predecir_imagen(imagen)


__all__ = ["barrer", "comparar", "construir", "describir", "exportar_sesion", "predecir_archivo", "pista", "predecir_valores", "usar_sesion"]
