"""AutoML Harness — interfaz Gradio (Integrante 3).

Flujo: 1) Datos → 2) Entrenamiento (curvas en vivo) o AutoML (búsqueda de hiperparámetros) →
3) Evaluación en Test → 4) Inferencia (ejemplos de Test y uso del modelo, ver ``uso_red/``), más una
pestaña de Benchmarks con el historial de corridas.

    python app.py          # http://127.0.0.1:7860
"""

from __future__ import annotations

import atexit
import html
import os
import queue
import shutil
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import json
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

import busqueda
import data_manager as dm
import enriquecimiento
import metrics
import ui_theme
from asistente.acciones import Accion, Receta, accion_para, aplicar_receta, consecuencia
from asistente.chat import PRIORIDADES, contexto_sesion, describir_propuesta, responder
from asistente.decision import revisar
from asistente.entrenamiento import aconsejar_entrenamiento, formatear_consejo
from asistente.perfil import Hallazgo
from intake import run_intake
from intake.context_loader import get_context
from intake.lectura import TEXT_SUFFIXES
from presets import DEFAULT_HPARAMS, PRESETS, load_engine, parse_hidden_layers
from asistente import preguntas_ui
from uso_red import biblioteca, ui as uso_red_ui

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "resultados"
RUNS_HISTORY_FILE = RESULTS_DIR / "historial_corridas.json"
SOURCE_BUILTIN, SOURCE_UPLOAD, SOURCE_WEB = "Dataset incluido", "Subir archivo", "Buscar en la web"
TASK_CHOICES = [("Clasificación", "classification"), ("Regresión", "regression")]
RUN_COLUMNS = [
    "hora", "dataset", "tarea", "lr", "batch", "optim", "capas", "dropout", "L2",
    "mejoras", "épocas", "mejor época", "early stop", "métrica test", "valor",
]
IMPROVEMENT_LABELS = {
    "batch_norm": "BN", "lr_scheduler": "sched", "grad_clip": "clip", "class_weights": "pesos", "augment": "aug",
}

MAX_PREGUNTAS = 6  # casillas fijas para las preguntas de negocio del asistente
_STOP_EVENTS: dict[str, threading.Event] = {}
_ENGINE = None
_TEMP_DIRS: list[Path] = []


def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)

def _upload_file_types() -> list[str]:
    ctx = get_context()
    native = list(ctx.get("accepted_native") or [".csv", ".zip"])
    extras = []
    for name in ctx.get("translators") or []:
        extras.extend(
            {
                "xlsx": [".xlsx"],
                "tsv": [".tsv"],
                "texto": sorted(TEXT_SUFFIXES),
                "json": [".json"],
                "jsonl": [".jsonl"],
                "gzip_delimited": [".gz"],
                "tar_images": [".tar", ".tgz", ".gz"],
            }.get(name, [])
        )
    # Formatos que no se leen pero sí se aceptan para explicar cómo exportarlos (Numbers, .xls…).
    return sorted({*native, *extras, ".numbers", ".xls", ".ods", ".parquet"})




def engine():
    """Devuelve la instancia cacheada del motor de entrenamiento activo."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = load_engine()
    return _ENGINE


# ---------------------------------------------------------------------------
# 1 · Datos
# ---------------------------------------------------------------------------


def _preview_from_path(
    path: Path,
    name: str,
    *,
    kind: str,
    default_target=None,
    default_task=None,
    intake_note: str = "",
    suggested_target=None,
    suggested_task=None,
    suggested_exclude=None,
):
    if kind == "image":
        paths, labels = dm.list_image_folder(path)
        counts = pd.Series(labels).value_counts().sort_index()
        rng = np.random.default_rng(0)
        picks = rng.choice(len(paths), size=min(12, len(paths)), replace=False)
        gallery = [(Image.open(paths[i]).copy(), labels[i]) for i in picks]
        raw = {"kind": "image", "path": str(path), "name": name}
        info = f"**{name}** · {len(paths)} imágenes · {len(counts)} clases: " + ", ".join(
            f"`{c}` ({n})" for c, n in counts.items()
        )
        if intake_note:
            info = f"{intake_note}\n\n{info}"
        return (
            raw,
            gr.update(value=None, visible=False),
            gr.update(value=gallery, visible=True),
            gr.update(choices=[], value=None, visible=False),
            gr.update(value="classification", interactive=False),
            gr.update(choices=[], value=[], visible=False),
            info,
            None,
            gr.update(visible=False),
            gr.update(choices=[], value=None, visible=False),
            gr.update(choices=[], value=[], visible=False),
            gr.update(choices=[], value=None, visible=False),
            gr.update(visible=False),
        )

    df = dm.read_csv(path)
    target = suggested_target if suggested_target in df.columns else None
    if target is None:
        target = default_target if default_target in df.columns else df.columns[-1]
    task = suggested_task or default_task or dm.infer_task(df[target])
    exclude_default = [c for c in (suggested_exclude or []) if c in df.columns and c != target]
    raw = {"kind": "tabular", "path": str(path), "name": name}
    nulls = int(df.isna().sum().sum())
    info = f"**{name}** · {len(df)} filas × {df.shape[1]} columnas · {nulls} valores nulos"
    if intake_note:
        info = f"{intake_note}\n\n{info}"
    return (
        raw,
        gr.update(value=df.head(15), visible=True),
        gr.update(value=None, visible=False),
        gr.update(choices=list(df.columns), value=target, visible=True),
        gr.update(value=task, interactive=True),
        gr.update(choices=[c for c in df.columns if c != target], value=exclude_default, visible=True),
        info,
        None,
        gr.update(visible=False),
        gr.update(choices=[], value=None, visible=False),
        gr.update(choices=[], value=[], visible=False),
        gr.update(choices=[], value=None, visible=False),
        gr.update(visible=False),
    )


def _format_intake_note(result: Any, resolved: Path) -> str:
    parts: list[str] = []
    if result.status == "translated":
        note = f"_Intake tradujo `{result.source_name}` → `{resolved.name}`"
        if result.edit_log:
            applied = [e for e in result.edit_log if e.get("applied")]
            note += f" ({len(applied)} ediciones aplicadas)_"
        else:
            note += "_"
        if result.llm.get("fallback"):
            note += " · LLM: mock/fallback (Ollama no disponible)"
        parts.append(note)
    warns = [f"- Aviso: {w.get('detail')}" for w in (result.warnings or []) if w.get("detail")]
    if warns:
        parts.append("**Avisos de intake:**\n" + "\n".join(warns))
    return "\n\n".join(parts)


def _extra_question(questions: list[Any]):
    for q in questions:
        qid = q["id"] if isinstance(q, dict) else q.id
        if qid in {"nested_json", "image_label_source"}:
            return q
    return None


def load_source(source_type: str, builtin_name: str, upload: Any):
    """Lee la fuente elegida y muestra una vista previa; todavía no parte ni preprocesa nada."""
    if source_type == SOURCE_BUILTIN:
        spec = dm.BUILTIN_DATASETS[builtin_name]
        path, name, kind = Path(spec["path"]), builtin_name, spec["kind"]
        return _preview_from_path(
            path,
            name,
            kind=kind,
            default_target=spec["target"],
            default_task=spec["task"],
        )

    if upload is None:
        raise gr.Error("Sube un archivo (CSV/ZIP u otro formato soportado por intake)")
    path = Path(upload if isinstance(upload, str) else upload.name)
    result = run_intake(path)
    if result.status == "rejected":
        raise gr.Error(result.reason or "No pude interpretar el archivo")
    if result.status == "needs_answer":
        sheet_q = next((q for q in result.questions if q.id == "sheet"), None)
        extra_q = _extra_question(result.questions)
        edit_choices = [f"{e.id} — {e.op}: {e.preview or e.args}" for e in result.proposed_edits if e.requires_confirm]
        md = "### Intake: hace falta tu validación\n"
        for q in result.questions:
            md += f"- **{q.id}**: {q.prompt}\n"
        if result.warnings:
            md += "\nAvisos:\n" + "\n".join(f"- {w.get('detail')}" for w in result.warnings)
        return (
            None,
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(choices=[], value=None, visible=False),
            gr.update(value="classification", interactive=True),
            gr.update(choices=[], value=[], visible=False),
            md,
            result.to_dict(),
            gr.update(value=md, visible=True),
            gr.update(
                choices=(sheet_q.choices if sheet_q else []),
                value=(sheet_q.choices[0] if sheet_q and sheet_q.choices else None),
                visible=bool(sheet_q),
                label=("Tabla del ZIP" if result.family == "zip_tabular" else "Hoja (sheet)") if sheet_q else "Hoja",
            ),
            gr.update(choices=edit_choices, value=[], visible=bool(edit_choices), label="Ediciones a aplicar"),
            gr.update(
                choices=(extra_q.choices if extra_q else []),
                value=None,
                visible=bool(extra_q),
                label=(extra_q.prompt if extra_q else "Pregunta adicional"),
            ),
            gr.update(visible=True),
        )

    resolved = result.resolved_path()
    if resolved is None:
        raise gr.Error("Intake no produjo un archivo usable")
    kind = result.output_kind or ("image" if resolved.suffix.lower() == ".zip" else "tabular")
    note = _format_intake_note(result, resolved)
    try:
        return _preview_from_path(
            resolved,
            result.source_name or resolved.name,
            kind=kind,
            intake_note=note,
            suggested_target=result.suggested_target,
            suggested_task=result.suggested_task,
            suggested_exclude=result.suggested_exclude,
        )
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def continue_intake(
    intake_pending: dict | None,
    sheet_value: str | None,
    approved_edits: list[str] | None,
    extra_choice: str | None = None,
):
    """Aplica respuestas del usuario y vuelve a correr intake."""
    if not intake_pending:
        raise gr.Error("No hay una validación de intake pendiente")
    source = intake_pending.get("source_path")
    if not source:
        raise gr.Error("Falta la ruta de origen en el estado de intake")
    answers: dict[str, str] = dict(intake_pending.get("answers") or {})
    if sheet_value:
        answers["sheet"] = sheet_value

    extra_q = _extra_question(intake_pending.get("questions") or [])
    if extra_q and extra_q["id"] not in answers:
        if extra_choice is None or str(extra_choice).strip() == "":
            raise gr.Error(f"Responde «{extra_q.get('prompt') or extra_q['id']}» antes de continuar.")
        answers[extra_q["id"]] = str(extra_choice)

    had_confirm_q = any(
        (q["id"] if isinstance(q, dict) else q.id) == "confirm_edits"
        for q in (intake_pending.get("questions") or [])
    )
    just_chose_sheet = bool(sheet_value and "sheet" not in (intake_pending.get("answers") or {}))
    ids = []
    for label in approved_edits or []:
        ids.append(str(label).split(" — ", 1)[0].strip())
    if ids:
        answers["confirm_edits"] = ",".join(ids)
    elif had_confirm_q and not just_chose_sheet:
        answers["confirm_edits"] = "ninguna"

    result = run_intake(source, answers=answers)
    if result.status == "rejected":
        raise gr.Error(result.reason or "Intake rechazó el archivo")
    if result.status == "needs_answer":
        # Todavía faltan preguntas
        sheet_q = next((q for q in result.questions if q.id == "sheet"), None)
        next_extra = _extra_question(result.questions)
        edit_choices = [f"{e.id} — {e.op}: {e.preview or e.args}" for e in result.proposed_edits if e.requires_confirm]
        md = "### Intake: aún faltan respuestas\n"
        for q in result.questions:
            md += f"- **{q.id}**: {q.prompt}\n"
        return (
            None,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.update(visible=False),
            md,
            result.to_dict(),
            gr.update(value=md, visible=True),
            gr.update(
                choices=(sheet_q.choices if sheet_q else []),
                value=(sheet_q.choices[0] if sheet_q and sheet_q.choices else None),
                visible=bool(sheet_q),
            ),
            gr.update(choices=edit_choices, value=[], visible=bool(edit_choices)),
            gr.update(
                choices=(next_extra.choices if next_extra else []),
                value=None,
                visible=bool(next_extra),
                label=(next_extra.prompt if next_extra else "Pregunta adicional"),
            ),
            gr.update(visible=True),
        )

    resolved = result.resolved_path()
    if resolved is None:
        raise gr.Error("Intake no produjo un archivo usable")
    kind = result.output_kind or ("image" if resolved.suffix.lower() == ".zip" else "tabular")
    note = _format_intake_note(result, resolved) or f"_Intake listo: `{result.source_name}` → `{resolved.name}`_"
    try:
        return _preview_from_path(
            resolved,
            result.source_name or resolved.name,
            kind=kind,
            intake_note=note,
            suggested_target=result.suggested_target,
            suggested_task=result.suggested_task,
            suggested_exclude=result.suggested_exclude,
        )
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def suggest_task(raw: dict | None, target: str):
    """Infiere el tipo de tarea y las columnas candidatas a excluir para la UI."""
    if not raw or raw.get("kind") != "tabular" or not target:
        return gr.skip(), gr.skip()
    df = dm.read_csv(raw["path"])
    return gr.update(value=dm.infer_task(df[target])), gr.update(choices=[c for c in df.columns if c != target], value=[])


def prepare_data(raw, target, task, exclude, seed, image_size, max_onehot, scaling, drop_duplicates, receta=None):
    """Prepara las particiones 80/10/10 sin data leakage y genera la ficha resumen."""
    if not raw:
        raise gr.Error("Primero carga un dataset")
    n_cambios = 0
    try:
        if raw["kind"] == "image":
            bundle = dm.prepare_images(raw["path"], image_size=int(image_size), seed=int(seed))
        else:
            df = dm.read_csv(raw["path"])
            extra: dict[str, Any] = {}
            if receta and receta.get("acciones"):
                # Cambios aceptados del asistente: fila a fila sobre el crudo + opciones de prepare_tabular.
                df, extra = aplicar_receta(df, Receta.from_dict(receta), target)
                n_cambios = len(receta["acciones"])
            # Las exclusiones aceptadas ya se copiaron al desplegable «Columnas a excluir», que es lo que
            # el usuario ve y puede seguir editando: manda el desplegable.
            extra.pop("exclude_columns", None)
            excluded = list(exclude or ())
            bundle = dm.prepare_tabular(
                df,
                target,
                task=task,
                seed=int(seed),
                exclude_columns=excluded,
                max_onehot=int(max_onehot),
                scaling=scaling,
                drop_duplicates=bool(drop_duplicates),
                **extra,
            )
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc)) from exc
    bundle.report["dataset"] = raw["name"]
    if n_cambios:
        bundle.report["receta_asistente"] = receta

    sizes = bundle.split.sizes()
    leak = bundle.report["leakage"]
    md = (
        f"### {raw['name']} listo\n"
        f"- Tarea: **{dict((v, k) for k, v in TASK_CHOICES)[bundle.task]}** · entrada `{list(bundle.input_shape)}` · "
        f"salidas **{bundle.n_outputs}**\n"
        f"- Partición (semilla {bundle.seed}): Train **{sizes['train']}** · Val **{sizes['val']}** · "
        f"Test **{sizes['test']}**\n"
        f"- Sin data leakage: particiones disjuntas · estadísticos ajustados solo con las "
        f"{leak['filas_usadas_para_ajustar']} filas de Train"
    )
    if n_cambios:
        md += f"\n- Se aplicaron {n_cambios} cambio(s) aceptado(s) del asistente (ver `receta_asistente` en el reporte)"
    for aviso in bundle.report.get("avisos", []):
        md += f"\n- ⚠️ {aviso}"
    return bundle, md, bundle.report, split_distribution(bundle)


# ---------------------------------------------------------------------------
# Asistente de datos (fase 1): revisa, propone y pregunta; el usuario confirma
# ---------------------------------------------------------------------------


def _ocultar_asistente():
    return (None, None, gr.update(visible=False))


def revisar_datos(raw, target):
    """El LLM revisa el dataset: decide ajustes técnicos y prepara preguntas de negocio."""
    if not raw:
        raise gr.Error("Primero carga un dataset")
    if raw["kind"] != "tabular":
        raise gr.Error("El asistente de datos revisa datasets tabulares (CSV); las imágenes no tienen columnas que limpiar")
    if not target:
        raise gr.Error("Elige primero la variable a predecir: de eso dependen las preguntas del asistente")
    rev = revisar(dm.read_csv(raw["path"]), target)

    meta = rev["llm"]
    quien = (f"Qwen local (`{meta.get('model')}`)" if meta.get("provider") == "ollama"
             else f"reglas automáticas ({meta.get('motivo', 'sin LLM')})")
    md = f"### Lo que ve el asistente\n{rev['resumen']}\n\n_Decide: {quien}._"
    if rev["automatico"]:
        md += "\n\n**Lo resuelvo yo, sin cambiar tu archivo:**\n" + "\n".join(f"- {a}" for a in rev["automatico"])
    if not (rev["propuestas"] or rev["preguntas"] or rev["preguntas_opcionales"]):
        md += "\n\nNo hay nada que tengas que decidir. Puedes preparar los datos."

    choices = [(f"{p['texto']} — {p['motivo']}".strip(" —"), p["id"]) for p in rev["propuestas"]]
    props = gr.update(choices=choices, value=[p["id"] for p in rev["propuestas"]], visible=bool(choices))

    slots, updates = [], []
    items = [(q, False) for q in rev["preguntas"]] + [(q, True) for q in rev["preguntas_opcionales"]]
    for q, opcional in items[:MAX_PREGUNTAS]:
        slots.append(q["id"])
        label = q["pregunta"].replace("**", "")
        if opcional:
            label = "(Opcional: el asistente cree que no hace falta) " + label
        updates.append(gr.update(visible=True, label=label, choices=["Sí", "No"], value=None, info=q["motivo"] or q["evidencia"]))
    updates += [gr.update(visible=False, value=None)] * (MAX_PREGUNTAS - len(updates))
    rev["slots"] = slots
    return (rev, md, props, *updates, gr.update(visible=True), "")


def aplicar_asistente(raw, rev, exclude, aceptadas, *respuestas):
    """Convierte lo que el usuario confirmó en una receta y la refleja en la pestaña."""
    if not rev:
        raise gr.Error("Primero pulsa «Revisar con el asistente»")
    receta = Receta()
    lineas: list[str] = []
    for p in rev["propuestas"]:
        if p["id"] in (aceptadas or []):
            receta.acciones.append(Accion.from_dict(p["accion"]))
            lineas.append(f"- [Aceptado] {p['texto']}")
        else:
            lineas.append(f"- [Rechazado] {p['texto']}")
    hallazgos = {h["id"]: Hallazgo(**h) for h in rev["hallazgos"]}
    for hid, resp in zip(rev.get("slots", []), respuestas):
        if not resp:
            continue
        h = hallazgos[hid]
        accion = accion_para(h, "sí" if resp == "Sí" else "no")
        if accion is None:
            lineas.append(f"- «{h.columna}»: respondiste {resp}; no hace falta cambiar nada.")
            continue
        receta.acciones.append(accion)
        lineas.append(f"- [Aceptado] «{h.columna}»: respondiste {resp}. {consecuencia(accion, dm.read_csv(raw['path']))}")
    receta_dict = receta.to_dict()
    nuevas = [c for a in receta.acciones if a.op == "excluir_columnas" for c in a.args["columnas"]]
    exclude_value = list(dict.fromkeys([*(exclude or []), *nuevas]))
    md = "### Cambios acordados con el asistente\n" + ("\n".join(lineas) if lineas else "- (ninguno)")
    md += f"\n\nSe aplicarán al pulsar **Preparar datos**. Receta: {len(receta.acciones)} acción(es)."
    return receta_dict, gr.update(value=exclude_value), md


def _ocultar_enriquecimiento():
    return (
        None,
        "",
        gr.update(choices=[], value=[], visible=False),
        gr.update(visible=False),
        "",
    )


WEB_SOURCE_CHOICES = [
    ("Oxford · OWID (país/año)", "owid"),
    ("Banco Mundial (país/año)", "worldbank"),
    ("UCI (UC Irvine)", "uci"),
    ("OpenML", "openml"),
    ("Hugging Face", "huggingface"),
    ("Wikipedia (ES/EN)", "wikipedia"),
]
WEB_SOURCE_DEFAULTS = ["owid", "worldbank", "uci", "openml", "huggingface"]


def _web_preview_html(
    web_payload: dict[str, Any] | None, seleccionada: str | None, consulta: str | None = ""
) -> str:
    if not web_payload or not seleccionada or seleccionada not in web_payload:
        return ""
    info = web_payload[seleccionada]
    gran = str(info.get("granularidad") or "registro")
    gran_txt = (
        "País / año (cada fila representa un país en un año)"
        if gran == "pais"
        else "Por registro individual (cada fila es una persona, objeto o transacción)"
    )
    fuente = str(info.get("fuente") or "Web")
    filas = int(info.get("filas") or 0)
    cols = int(info.get("columnas") or 0)
    dims = f" · {filas:,}×{cols}" if filas > 0 and cols > 0 else ""
    desc = str(info.get("descripcion") or "").strip()
    desc_html = f'<p style="margin:0.35rem 0 0;color:#8A99B0;font-size:0.82rem;">{html.escape(desc)}</p>' if desc else ""
    warn_html = ""
    if enriquecimiento.consulta_pide_pais(consulta or "") and gran != "pais":
        warn_html = ui_theme.render_alert(
            ["Pediste datos por país, pero en este dataset cada fila es un caso individual."],
            nivel="warn",
        )
    titulo_html = html.escape(str(info.get("titulo") or seleccionada))
    url_raw = str(info.get("url") or "")
    link_html = (
        f' · <a href="{html.escape(url_raw)}" target="_blank" rel="noopener">ver ficha</a>'
        if url_raw.startswith(("http://", "https://"))
        else ""
    )
    return (
        f'{warn_html}'
        '<div class="harness-alert harness-alert--ok" style="background:rgba(18,23,33,0.9);'
        'border-color:#283952;color:#F1F5F9;">'
        f'<strong>{titulo_html}</strong> · {html.escape(fuente)}{dims}{link_html}'
        f'<br><span style="color:#7DD3FC;font-size:0.82rem;">Unidad: {html.escape(gran_txt)}</span>'
        f"{desc_html}"
        "</div>"
    )


def buscar_web_ui(fuentes_o_modo: str | list[str] | None, consulta_o_url: str):
    """Busca datasets públicos en OWID, Banco Mundial, UCI, OpenML, Hugging Face, Wikipedia o URL."""
    texto_q = (consulta_o_url or "").strip()
    es_url = texto_q.lower().startswith(("http://", "https://"))
    try:
        if isinstance(fuentes_o_modo, str):
            items = enriquecimiento.buscar_datasets_web(texto_q, modo=fuentes_o_modo)
        else:
            sel = [str(x).strip() for x in (fuentes_o_modo or []) if str(x).strip()]
            if not sel and not es_url:
                return (
                    None,
                    ui_theme.render_alert(["Elige al menos una fuente para buscar."], nivel="missing"),
                    gr.update(choices=[], value=None, visible=False),
                    gr.update(visible=False),
                )
            items = enriquecimiento.buscar_datasets_web(texto_q, fuentes_sel=sel or None)
    except (ValueError, enriquecimiento.FuenteError) as exc:
        raise gr.Error(str(exc)) from exc
    if not items:
        return (
            None,
            "No encontré datasets públicos para esa consulta. Prueba otro término o pega directo una URL `.csv`.",
            gr.update(choices=[], value=None, visible=False),
            gr.update(visible=False),
        )
    work = Path(tempfile.mkdtemp(prefix="automl_web_"))
    _TEMP_DIRS.append(work)
    payload: dict[str, dict[str, Any]] = {}
    choices: list[tuple[str, str]] = []
    fuentes_halladas: list[str] = []
    for item in items:
        meta = dict(item)
        df_item = meta.pop("df", None)
        fuente_lbl = str(meta.get("fuente") or "Web")
        if fuente_lbl not in fuentes_halladas:
            fuentes_halladas.append(fuente_lbl)
        comun = {
            "titulo": item["titulo"],
            "url": item["url"],
            "fuente": fuente_lbl,
            "granularidad": item.get("granularidad", "registro"),
            "descripcion": item.get("descripcion", ""),
            "filas": item.get("filas", 0),
            "columnas": item.get("columnas", 0),
        }
        if isinstance(df_item, pd.DataFrame):
            csv_p = work / f"{item['id']}.csv"
            df_item.to_csv(csv_p, index=False, encoding="utf-8")
            payload[item["id"]] = {"path": str(csv_p), **comun}
        else:
            payload[item["id"]] = {"item": meta, **comun}
        choices.append((item["etiqueta"], item["id"]))
    primero = items[0]
    resumen_fuentes = ", ".join(fuentes_halladas[:5])
    gran_primero = "país/año" if primero.get("granularidad") == "pais" else "registro individual"
    md = (
        f"Encontré **{len(items)}** dataset(s) ({resumen_fuentes}). "
        f"Mejor coincidencia ({gran_primero}): `{primero['titulo']}`."
    )
    if enriquecimiento.consulta_pide_pais(texto_q) and primero.get("granularidad") != "pais":
        md += " _Aviso: pediste datos por país, pero la primera coincidencia es por registro individual._"
    return (
        payload,
        md,
        gr.update(choices=choices, value=choices[0][1], visible=True),
        gr.update(visible=True),
    )


def importar_tabla_web_ui(web_payload: dict[str, Any] | None, seleccionada: str | None):
    """Carga (y descarga bajo demanda si aplica) el dataset web elegido en ``1 · Datos``."""
    if not web_payload or not seleccionada or seleccionada not in web_payload:
        raise gr.Error("Primero busca y elige un dataset de la lista.")
    info = web_payload[seleccionada]
    default_target: str | None = None
    if info.get("path"):
        path = Path(info["path"])
        if not path.is_file():
            raise gr.Error("El archivo temporal expiró; vuelve a buscar el dataset.")
    else:
        try:
            df, default_target = enriquecimiento.descargar_dataset_web(info["item"])
        except (ValueError, enriquecimiento.FuenteError) as exc:
            raise gr.Error(str(exc)) from exc
        work = Path(tempfile.mkdtemp(prefix="automl_web_dl_"))
        _TEMP_DIRS.append(work)
        path = work / "dataset_web.csv"
        df.to_csv(path, index=False, encoding="utf-8")

    fuente = info.get("fuente") or "fuente pública"
    gran_txt = "cada fila = un país en un año" if info.get("granularidad") == "pais" else "cada fila = un caso individual"
    nota = f"_Importado de {fuente} ({gran_txt}): [{info['titulo']}]({info['url']})_"
    return _preview_from_path(
        path,
        f"{info['titulo']} (web)",
        kind="tabular",
        intake_note=nota,
        suggested_target=default_target,
    )


def diagnosticar_enriquecimiento_ui(
    raw: dict | None,
    target: str | None,
    exclude: list[str] | None,
    pregunta: str | None,
):
    """Evalúa localmente si el dataset necesita datos externos y explica por qué."""
    if not raw:
        raise gr.Error("Primero carga un dataset")
    if raw.get("kind") != "tabular":
        raise gr.Error("El enriquecimiento externo solo aplica a datasets tabulares (CSV)")
    df = dm.read_csv(raw["path"])
    plan = enriquecimiento.diagnosticar_enriquecimiento(
        df, target=target, pregunta=pregunta or "", exclude=exclude
    )
    etiqueta_modo = {
        "suficiente": "Dataset suficiente",
        "mejorar_train": "Faltan variables predictivas para entrenar",
        "responder_pregunta": "Falta dato externo para tu pregunta",
    }[plan.modo]
    lineas = [f"### {etiqueta_modo}", plan.resumen]
    detalles: list[str] = []
    if plan.propuestas:
        detalles.append("**Variables verificadas por relevancia:**")
        for p in plan.propuestas:
            riesgo = f" · fuga temporal {p.riesgo_fuga_temporal}" if p.riesgo_fuga_temporal != "bajo" else ""
            detalles.append(
                f"- `{p.nombre_columna}` (llave: `{p.columna_llave or 'URL'}`, tipo: `{p.tipo_entidad}`, "
                f"relevancia {p.score_relevancia:.0%}{riesgo}): {p.justificacion_relevancia}"
            )
    if plan.rechazadas:
        detalles.append("\n**Descartadas antes de buscar (ruido o fuga):**")
        for r in plan.rechazadas:
            detalles.append(f"- `{r['columna']}`: {r['motivo']}")
    if plan.avisos_fuga_temporal:
        detalles.append("\n**Avisos de fuga temporal:**")
        for a in plan.avisos_fuga_temporal:
            detalles.append(f"- Aviso: {a}")
    if detalles:
        resumen_det = f"Ver detalle ({len(plan.propuestas)} variable(s) propuesta(s))"
        lineas.append(
            f'<details class="clean-details"><summary>{resumen_det}</summary>\n\n'
            + "\n".join(detalles)
            + "\n\n</details>"
        )

    choices = [
        (f"{p.nombre_columna} — {p.descripcion} (rel. {p.score_relevancia:.0%})", p.nombre_columna)
        for p in plan.propuestas
    ]
    return (
        plan.to_dict(),
        "\n".join(lineas),
        gr.update(choices=choices, value=[p.nombre_columna for p in plan.propuestas], visible=bool(choices)),
        gr.update(visible=bool(choices)),
        "",
    )


def ejecutar_enriquecimiento_ui(
    raw: dict | None,
    target: str | None,
    exclude: list[str] | None,
    plan_dict: dict | None,
    seleccionadas: list[str] | None,
    fuente: str,
    url_publica: str | None,
    max_entidades: int,
):
    """Descarga, desambigua, verifica citas y fusiona columnas aprobadas en el dataset activo."""
    if not raw or raw.get("kind") != "tabular":
        raise gr.Error("Primero carga un dataset tabular")
    if not plan_dict:
        raise gr.Error("Primero pulsa «Diagnosticar relevancia»")
    plan = enriquecimiento.PlanEnriquecimiento.from_dict(plan_dict)
    sel = set(seleccionadas or [])
    elegidas = [p for p in plan.propuestas if p.nombre_columna in sel]
    if not elegidas:
        raise gr.Error("Selecciona al menos una variable para buscar")

    df = dm.read_csv(raw["path"])
    try:
        res = enriquecimiento.ejecutar_enriquecimiento(
            df,
            elegidas,
            fuente=fuente,
            url_publica=url_publica,
            target=target,
            max_entidades=int(max_entidades),
        )
    except (ValueError, enriquecimiento.FuenteError) as exc:
        raise gr.Error(str(exc)) from exc

    resumen_txt = (
        f"**Resultado:** {len(res.columnas_agregadas)} columna(s) agregada(s), "
        f"{len(res.columnas_rechazadas)} rechazada(s) · peticiones={res.peticiones_red} · caché={res.cache_hits}"
    )
    detalles_ej: list[str] = []
    for rep in res.columnas_agregadas:
        detalles_ej.append(f"- [Agregada] `{rep.nombre_columna}`: cobertura {rep.cobertura:.0%} ({rep.verificados}/{rep.total_filas})")
        for c in rep.citas_muestra[:2]:
            detalles_ej.append(f"  - _{c['entidad']}_ = `{c['valor']}` (cita: «{c['cita'][:90]}»)")
    for rep in res.columnas_rechazadas:
        detalles_ej.append(f"- [Rechazada] `{rep.nombre_columna}`: {rep.motivo_rechazo}")
    for aviso in res.avisos:
        detalles_ej.append(f"- {aviso}")
    if detalles_ej:
        status_md = (
            f"{resumen_txt}\n\n"
            '<details class="clean-details"><summary>Ver detalle y citas</summary>\n\n'
            + "\n".join(detalles_ej)
            + "\n\n</details>"
        )
    else:
        status_md = resumen_txt

    if not res.columnas_agregadas:
        return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), status_md, gr.skip(), gr.skip(), gr.skip())

    out_dir = Path(tempfile.mkdtemp(prefix="automl_enriq_"))
    _TEMP_DIRS.append(out_dir)
    out_csv = out_dir / "dataset_enriquecido.csv"
    enriquecimiento.guardar_resultado(res, out_csv)

    df_out = res.df_enriquecido
    new_raw = {"kind": "tabular", "path": str(out_csv), "name": f"{raw['name']} (enriquecido)"}
    chosen_target = target if target in df_out.columns else str(df_out.columns[-1])
    new_exclude = [c for c in (exclude or []) if c in df_out.columns and c != chosen_target]
    nulls = int(df_out.isna().sum().sum())
    info = f"**{new_raw['name']}** · {len(df_out)} filas × {df_out.shape[1]} columnas · {nulls} valores nulos"
    return (
        new_raw,
        gr.update(value=df_out.head(15), visible=True),
        gr.update(choices=list(df_out.columns), value=chosen_target, visible=True),
        gr.update(choices=[c for c in df_out.columns if c != chosen_target], value=new_exclude, visible=True),
        info,
        status_md,
        None,
        None,
        gr.update(visible=False),
    )


def split_distribution(bundle: dm.DataBundle) -> pd.DataFrame:
    """Resume el tamaño y distribución de Train, Validation y Test."""
    if bundle.task == "regression":
        rows = []
        for s in ("train", "val", "test"):
            y = bundle.inverse_target(bundle.arrays(s)[1]).ravel()
            rows.append({"partición": s, "n": len(y), "media": y.mean().round(3), "desv": y.std().round(3),
                         "mín": y.min().round(3), "máx": y.max().round(3)})
        return pd.DataFrame(rows)
    table = {"clase": bundle.class_names}
    for s in ("train", "val", "test"):
        table[s] = np.bincount(bundle.arrays(s)[1], minlength=bundle.n_outputs)
    return pd.DataFrame(table)


def apply_preset(source_type: str, builtin_name: str):
    """Carga los hiperparámetros sugeridos según la fuente seleccionada."""
    hp = PRESETS.get(builtin_name, DEFAULT_HPARAMS) if source_type == SOURCE_BUILTIN else DEFAULT_HPARAMS
    return (
        hp["learning_rate"], hp["batch_size"], hp["epochs"], hp["optimizer"], hp["weight_decay"],
        ", ".join(map(str, hp["hidden_layers"])), hp["dropout"], hp["patience"],
        *improvement_values(hp),
    )


def improvement_values(hp: dict) -> tuple:
    """Valores de los controles de 'Mejoras de entrenamiento' para un dict de hiperparámetros."""
    return (
        bool(hp.get("batch_norm", False)),
        hp.get("lr_scheduler", "none") == "plateau",
        float(hp.get("grad_clip", 0.0)),
        bool(hp.get("class_weights", False)),
        bool(hp.get("augment", False)),
    )


def improvement_kwargs(batch_norm, scheduler, grad_clip, class_weights, augment) -> dict:
    """Normaliza los controles de estabilidad de entrenamiento a un diccionario para TrainConfig."""
    return {
        "batch_norm": bool(batch_norm),
        "lr_scheduler": "plateau" if scheduler else "none",
        "grad_clip": float(grad_clip or 0.0),
        "class_weights": bool(class_weights),
        "augment": bool(augment),
    }


# ---------------------------------------------------------------------------
# 2 · Entrenamiento
# ---------------------------------------------------------------------------


def sugerir_entrenamiento(bundle, prioridad=None):
    """Calcula la TrainConfig propuesta (LLM o reglas) y prepara la tarjeta Aplicar/Descartar."""
    if bundle is None:
        raise gr.Error("Primero prepara los datos en la pestaña 1")
    propuesta = aconsejar_entrenamiento(bundle, prioridad=prioridad)
    consejo = formatear_consejo(propuesta).replace("### 🧠 Asesor", "### Asesor")
    return propuesta, gr.update(value=consejo, visible=True), gr.update(visible=True)


def aplicar_consejo_entrenamiento(propuesta):
    """Llena los controles de la pestaña Entrenamiento con la propuesta confirmada."""
    if not propuesta:
        raise gr.Error("No hay una propuesta de configuración pendiente")
    cfg = propuesta["config_dict"]
    hp_values = (
        cfg["learning_rate"],
        cfg["batch_size"],
        cfg["epochs"],
        cfg["optimizer"],
        cfg["weight_decay"],
        ", ".join(map(str, cfg["hidden_layers"])),
        cfg["dropout"],
        cfg["patience"],
        *improvement_values(cfg),
    )
    msg = "**Configuración del asistente aplicada** a los controles. Revísala o pulsa **Entrenar**."
    return (*hp_values, None, gr.update(visible=False), msg)


def descartar_consejo_entrenamiento():
    """Oculta la tarjeta del asesor sin modificar los controles actuales."""
    return None, gr.update(visible=False)


def loss_frame(history) -> pd.DataFrame:
    """Formato largo para gr.LinePlot. Sin historial devuelve ``None``: en Gradio 5.50 un plot que
    recibe un DataFrame vacío deja de redibujarse con las actualizaciones siguientes."""
    if not history:
        return None
    epochs, losses, curves = [], [], []
    for h in history:
        epochs += [h.epoch, h.epoch]
        losses += [float(h.train_loss), float(h.val_loss)]
        curves += ["Train", "Validación"]
    return pd.DataFrame(
        {
            "epoca": pd.Series(epochs, dtype="int64"),
            "perdida": pd.Series(losses, dtype="float64"),
            "curva": pd.Series(curves, dtype="object"),
        }
    )


def status_text(history, max_epochs: int, task: str, done: bool = False, result=None) -> str:
    """Formatea el progreso por época y el mejor resultado observado en validación."""
    if not history:
        return "Preparando el entrenamiento…"
    last = history[-1]
    best = min(history, key=lambda h: h.val_loss)
    metric_name = "accuracy val" if task == "classification" else "RMSE val (estandarizado)"
    metric_val = metrics.format_metric("accuracy" if task == "classification" else "rmse", last.val_metric)
    lines = [
        f"**Época {last.epoch}/{max_epochs}** · train loss `{last.train_loss:.4f}` · val loss `{last.val_loss:.4f}` · "
        f"{metric_name} `{metric_val}`",
        f"Mejor época hasta ahora: **{best.epoch}** (val loss `{best.val_loss:.4f}`)",
    ]
    if done and result is not None:
        why = "Early Stopping: la pérdida de validación dejó de mejorar" if result.stopped_early else "se completaron las épocas"
        lines.append(f"Terminado ({why}). Se restauraron los pesos de la época **{result.best_epoch}**.")
    return "\n\n".join(lines)


def run_training(bundle, lr, batch_size, epochs, optimizer, weight_decay, hidden, dropout, patience, seed,
                 request: gr.Request, batch_norm=False, scheduler=False, grad_clip=0.0, class_weights=False,
                 augment=False):
    """Ejecuta el entrenamiento manual en segundo plano y transmite épocas en vivo a la UI."""
    if bundle is None:
        raise gr.Error("Primero prepara los datos en la pestaña 1")
    try:
        layers = parse_hidden_layers(hidden)
    except ValueError as exc:
        raise gr.Error(f"Capas ocultas inválidas: {exc}") from exc

    eng = engine()
    session = getattr(request, "session_hash", None) or "local"
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    config = eng.TrainConfig(
        learning_rate=float(lr),
        batch_size=int(batch_size),
        epochs=int(epochs),
        optimizer=optimizer,
        weight_decay=float(weight_decay),
        hidden_layers=layers,
        dropout=float(dropout),
        patience=int(patience),
        seed=int(seed),
        **improvement_kwargs(batch_norm, scheduler, grad_clip, class_weights, augment),
        checkpoint_path=CHECKPOINT_DIR / f"best_{session[:8]}_{datetime.now():%Y%m%d_%H%M%S}.pt",
    )
    stop = threading.Event()
    _STOP_EVENTS[session] = stop
    events: queue.Queue = queue.Queue()
    outcome: dict[str, Any] = {}

    def worker():
        try:
            outcome["result"] = eng.train(bundle, config, on_epoch_end=events.put, should_stop=stop.is_set)
        except BaseException as exc:  # se reporta en la UI
            outcome["error"] = exc
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    history = []
    yield loss_frame(history), status_text(history, config.epochs, bundle.task), None, None
    while (item := events.get()) is not None:
        history.append(item)
        yield loss_frame(history), status_text(history, config.epochs, bundle.task), None, None
    _STOP_EVENTS.pop(session, None)

    if isinstance(outcome.get("error"), NotImplementedError):
        msg = (
            "**El motor de entrenamiento todavía no está implementado** "
            f"(`trainer_engine.py`, Integrante 2): {outcome['error']}"
        )
        yield loss_frame(history), msg, None, None
        return
    if "error" in outcome:
        raise gr.Error(f"Error durante el entrenamiento: {outcome['error']}")
    result = outcome["result"]
    hp = {k: v for k, v in asdict(config).items() if k != "checkpoint_path"}
    hp["origen"] = "manual"
    yield (
        loss_frame(result.history),
        status_text(result.history, config.epochs, bundle.task, done=True, result=result),
        result,
        hp,
    )


def stop_training(request: gr.Request):
    """Solicita detener el entrenamiento o búsqueda activa de la sesión al finalizar la época."""
    session = getattr(request, "session_hash", None) or "local"
    if session in _STOP_EVENTS:
        _STOP_EVENTS[session].set()
        gr.Info("Se detendrá al terminar la época actual")


def _prioridad_md(prioridad: dict | None) -> str:
    if isinstance(prioridad, dict) and prioridad.get("prioridad"):
        desc = prioridad.get("descripcion") or prioridad.get("prioridad")
        return f"**Prioridad activa (del chat):** {desc} Auto-Train ajustará métrica y pesos."
    return "**Prioridad activa:** equilibrio estándar (cuéntale al asistente en el chat si un error te cuesta más)."


def run_search(
    bundle,
    n_trials,
    max_epochs,
    patience,
    search_seed,
    train_seed,
    request: gr.Request,
    class_weights=False,
    augment=False,
    prioridad=None,
    auto_mode=False,
    retrain_epochs=0,
):
    """Búsqueda aleatoria o Auto-Train inteligente sobre Validation; Test se evalúa después, una vez."""
    if bundle is None:
        raise gr.Error("Primero prepara los datos en la pestaña 1")
    eng = engine()
    session = getattr(request, "session_hash", None) or "local"
    strategy = busqueda.recommend_search_strategy(bundle, prioridad) if auto_mode else None
    stop = threading.Event()
    _STOP_EVENTS[session] = stop
    events: queue.Queue = queue.Queue()
    outcome: dict[str, Any] = {}
    ckpt = CHECKPOINT_DIR / f"automl_{session[:8]}_{datetime.now():%Y%m%d_%H%M%S}.pt"

    def worker():
        try:
            if auto_mode:
                outcome["search"] = busqueda.auto_train(
                    bundle,
                    eng,
                    prioridad=prioridad,
                    n_trials=int(n_trials),
                    search_epochs=int(max_epochs),
                    final_epochs=int(retrain_epochs),
                    patience=int(patience),
                    seed=int(search_seed),
                    train_seed=int(train_seed),
                    checkpoint_path=ckpt,
                    on_trial_end=lambda t, b: events.put(("trial", (t, b))),
                    on_status=lambda msg: events.put(("status", msg)),
                    should_stop=stop.is_set,
                )
            else:
                base = {
                    **DEFAULT_HPARAMS,
                    "epochs": int(max_epochs),
                    "patience": int(patience),
                    "seed": int(train_seed),
                    "class_weights": bool(class_weights),
                    "augment": bool(augment),
                }
                outcome["search"] = busqueda.random_search(
                    bundle,
                    eng,
                    base,
                    n_trials=int(n_trials),
                    seed=int(search_seed),
                    checkpoint_path=ckpt,
                    on_trial_end=lambda t, b: events.put(("trial", (t, b))),
                    should_stop=stop.is_set,
                    retrain_epochs=int(retrain_epochs),
                    on_status=lambda msg: events.put(("status", msg)),
                )
        except BaseException as exc:  # se reporta en la UI
            outcome["error"] = exc
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    trials: list = []
    no_change = (gr.skip(),) * (len(HP_FIELDS) + 2)
    intro = (
        f"**Auto-Train** ({strategy['explanation']}) · {int(n_trials)} candidatos con poda multi-ronda…"
        if strategy is not None
        else f"Intento 1/{int(n_trials)} en curso…"
    )
    yield busqueda.trials_table(trials), intro, *no_change
    while (item := events.get()) is not None:
        kind, payload = item
        if kind == "status":
            yield busqueda.trials_table(trials), str(payload), *no_change
            continue
        trial, best = payload
        trials.append(trial)
        prefix = f"Ronda **{trial.round}** · Intento **#{trial.number}**" if auto_mode else f"Intento **{trial.number}/{int(n_trials)}**"
        if trial.scoring != "val_loss":
            status = (
                f"{prefix} listo · {busqueda.SCORING_LABELS[trial.scoring]} "
                f"`{trial.score:.4f}` (val loss `{trial.best_val_loss:.4f}`) · "
                f"mejor hasta ahora: intento **{best.number}** (`{best.score:.4f}`)"
            )
        else:
            status = (
                f"{prefix} listo · val loss `{trial.best_val_loss:.4f}` · "
                f"mejor hasta ahora: intento **{best.number}** (val loss `{best.best_val_loss:.4f}`)"
            )
        yield busqueda.trials_table(trials), status, *no_change
    _STOP_EVENTS.pop(session, None)
    if "error" in outcome:
        raise gr.Error(f"Error durante la búsqueda: {outcome['error']}")
    search = outcome["search"]
    if search.best is None:
        yield busqueda.trials_table(trials), "Búsqueda detenida antes de terminar el primer intento.", *no_change
        return
    best_hp = dict(search.best.hparams)
    hp = {k: v for k, v in best_hp.items() if k != "checkpoint_path"}
    hp["origen"] = f"Auto-Train #{search.best.number}" if auto_mode else f"AutoML #{search.best.number}"
    hp["criterio"] = search.meta.get("criterio")
    retrain_note = (
        f" Ganador reentrenado a **{search.meta['retrain_epochs']}** épocas "
        f"(mejor época **{search.meta['retrain_best_epoch']}**, val loss `{search.meta['retrain_best_val_loss']:.4f}`)."
        if search.meta.get("retrained")
        else ""
    )
    halving_note = (
        f" Cómputo: **{search.meta.get('total_epochs', 0)}** épocas totales "
        f"(ahorro estimado de **{search.meta.get('epochs_saved', 0)}** épocas vs búsqueda plana)."
        if search.meta.get("method") == "successive_halving"
        else ""
    )
    score_txt = (
        f"{search.meta.get('criterio')} `{search.best.score:.4f}`, val loss `{search.best.best_val_loss:.4f}`"
        if search.best.scoring != "val_loss"
        else f"val loss `{search.best.best_val_loss:.4f}`"
    )
    status = (
        f"{len(search.trials)} evaluaciones{' (detenida)' if search.stopped else ''}. Ganador: intento "
        f"**{search.best.number}** ({score_txt}).{retrain_note}{halving_note} Sus hiperparámetros ya están cargados en la "
        "pestaña 2, el modelo se evaluó en Test en la pestaña 3 y quedó listo en la pestaña 4."
    )
    hp_values = (
        best_hp["learning_rate"], best_hp["batch_size"], best_hp["epochs"], best_hp["optimizer"],
        best_hp["weight_decay"], ", ".join(map(str, best_hp["hidden_layers"])), best_hp["dropout"],
        best_hp["patience"], *improvement_values(best_hp),
    )
    yield busqueda.trials_table(search.trials), status, *hp_values, search.best_result, hp


# ---------------------------------------------------------------------------
# 3 · Evaluación en Test  ·  Benchmarks
# ---------------------------------------------------------------------------


def evaluate(bundle, result, hp, runs):
    """Evalúa el modelo entrenado una sola vez sobre el Test Set sellado y registra la corrida."""
    n_out = 9
    if bundle is None or result is None:
        return (gr.skip(),) * n_out
    res = metrics.evaluate_test(engine(), result.model, bundle)
    name, value = res["headline"]
    val_txt = metrics.format_metric(name, value)
    is_clf = bundle.task == "classification"
    headline = (
        f"### Test Set aislado ({res['n_test']} ejemplos) · {name} = **{val_txt}**\n"
        "Evaluado una sola vez con los pesos de la mejor época según Validation; Test no participó "
        "en el entrenamiento, en el Early Stopping ni en el preprocesamiento."
    )
    if is_clf:
        cm = metrics.confusion_frame(res["confusion_matrix"], bundle.class_names)
        per_class = res["per_class"]
        scatter = None
    else:
        cm = per_class = pd.DataFrame()
        scatter = pd.DataFrame({"real": res["y_true"], "predicho": res["y_pred"]})

    run = {
        "hora": datetime.now().strftime("%H:%M:%S"),
        "dataset": bundle.report.get("dataset", "?"),
        "tarea": bundle.task,
        "lr": hp["learning_rate"],
        "batch": hp["batch_size"],
        "optim": hp["optimizer"],
        "capas": "-".join(map(str, hp["hidden_layers"])) or "lineal",
        "dropout": hp["dropout"],
        "L2": hp["weight_decay"],
        "mejoras": " ".join(lbl for k, lbl in IMPROVEMENT_LABELS.items() if hp.get(k) not in (None, False, 0, 0.0, "none"))
        + (f" [{hp['origen']}]" if str(hp.get("origen", "manual")) != "manual" else ""),
        "épocas": len(result.history),
        "mejor época": result.best_epoch,
        "early stop": "sí" if result.stopped_early else "no",
        "métrica test": name,
        "valor": val_txt,
    }
    runs = [*(runs or []), run]
    _guardar_historial_corridas(runs)
    return (
        res,
        headline,
        metrics.summary_rows(res, bundle.task),
        gr.update(value=cm, visible=is_clf),
        gr.update(value=per_class, visible=is_clf),
        gr.update(value=scatter, visible=not is_clf),
        str(result.checkpoint_path),
        runs,
        pd.DataFrame(runs, columns=RUN_COLUMNS),
    )


def _cargar_historial_corridas() -> list[dict[str, Any]]:
    if os.environ.get("PYTEST_CURRENT_TEST") or not RUNS_HISTORY_FILE.is_file():
        return []
    try:
        data = json.loads(RUNS_HISTORY_FILE.read_text(encoding="utf-8"))
        rows = list(data) if isinstance(data, list) else []
        for r in rows:
            if (
                isinstance(r, dict)
                and str(r.get("métrica test") or "").lower() in metrics.PERCENT_METRICS
                and isinstance(r.get("valor"), (int, float))
                and 0.0 <= float(r["valor"]) <= 1.0
            ):
                r["valor"] = metrics.format_metric(str(r["métrica test"]), r["valor"])
        return rows
    except (OSError, ValueError):
        return []


def _guardar_historial_corridas(runs: list[dict[str, Any]]) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = RUNS_HISTORY_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(runs[-100:], ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(RUNS_HISTORY_FILE)
    except OSError:
        pass


def load_saved_benchmarks() -> str:
    """Lee las tablas reproducibles de benchmarks guardadas en disco."""
    partes: list[str] = []
    path = RESULTS_DIR / "benchmarks.md"
    if path.exists():
        partes.append(path.read_text(encoding="utf-8"))
    else:
        partes.append("_Aún no hay benchmarks guardados. Genéralos con `python scripts/benchmark.py`._")
    auto_path = RESULTS_DIR / "benchmark_automl.md"
    if auto_path.exists():
        partes.append("### Benchmark Auto-Train (`fixed` vs `random` vs `halving`)\n\n" + auto_path.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(partes)


# ---------------------------------------------------------------------------
# 4 · Inferencia
# ---------------------------------------------------------------------------


def show_sample(bundle, eval_res, idx):
    """Muestra un ejemplo del Test Set junto con su valor real y predicción del modelo."""
    if bundle is None or eval_res is None:
        raise gr.Error("Entrena y evalúa un modelo primero")
    n = len(bundle.y_test)
    idx = int(idx) % n
    if bundle.kind == "image":
        img = gr.update(value=Image.open(bundle.raw_test[idx]).copy(), visible=True)
        row = gr.update(visible=False)
    else:
        img = gr.update(visible=False)
        row = gr.update(value=bundle.raw_test.drop(columns=[bundle.target]).iloc[[idx]], visible=True)

    if bundle.task == "classification":
        true = bundle.class_names[int(bundle.y_test[idx])]
        probs = eval_res["proba"][idx]
        pred = bundle.class_names[int(probs.argmax())]
        mark = "[acierto]" if pred == true else "[error]"
        md = f"Ejemplo **{idx + 1}/{n}** del Test Set · real: **{true}** · predicho: **{pred}** {mark}"
        label = gr.update(value={c: float(p) for c, p in zip(bundle.class_names, probs)}, visible=True)
    else:
        true, pred = eval_res["y_true"][idx], eval_res["y_pred"][idx]
        md = f"Ejemplo **{idx + 1}/{n}** del Test Set · real: **{true:.3f}** · predicho: **{pred:.3f}** (error {pred - true:+.3f})"
        label = gr.update(visible=False)
    return img, row, md, label


def random_index(bundle):
    """Devuelve un índice aleatorio válido dentro del Test Set del bundle."""
    if bundle is None:
        raise gr.Error("Prepara los datos primero")
    return int(np.random.default_rng().integers(len(bundle.y_test)))


def export_results(bundle, result, hp, eval_res, runs):
    """Empaqueta hiperparámetros, curva, métricas de Test y corridas en un JSON y un CSV."""
    if bundle is None or result is None or eval_res is None:
        raise gr.Error("Entrena y evalúa un modelo primero")
    keys = (["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro", "top3_accuracy"]
            if bundle.task == "classification" else ["mae", "rmse", "r2", "error_mediano", "sesgo"])
    payload = {
        "dataset": bundle.report.get("dataset"),
        "tarea": bundle.task,
        "particiones": bundle.split.sizes(),
        "hiperparametros": hp,
        "mejor_epoca": result.best_epoch,
        "early_stopping": result.stopped_early,
        "historial": [asdict(h) for h in result.history],
        "test": {k: float(eval_res[k]) for k in keys if k in eval_res},
        "checkpoint": str(result.checkpoint_path),
    }
    if bundle.task == "classification":
        payload["matriz_confusion"] = np.asarray(eval_res["confusion_matrix"]).tolist()
        payload["clases"] = bundle.class_names
    out_dir = Path(tempfile.mkdtemp(prefix="automl_export_"))
    _TEMP_DIRS.append(out_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"resultado_{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    csv_path = out_dir / f"corridas_{stamp}.csv"
    pd.DataFrame(runs or [], columns=RUN_COLUMNS).to_csv(csv_path, index=False)
    return [str(json_path), str(csv_path)]


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------

BIENVENIDA = (
    "¡Hola! Soy tu asistente. Conozco de modelos; tú conoces tu negocio. Cuéntame qué quieres lograr "
    "(por ejemplo: *«quiero saber qué clientes se van a ir»*) o pregúntame lo que quieras sobre tus datos "
    "y tus resultados, en cualquier pestaña."
)
SUGERENCIAS = ["¿Qué hago ahora?", "¿Mis datos están bien?", "Explícame lo que ves"]


def _df_de(raw):
    return dm.read_csv(raw["path"]) if raw and raw.get("kind") == "tabular" else None


def chat_enviar(msg, history, raw, target, task, exclude, revision, receta, bundle, result, hp, eval_res,
                prioridad, pestana):
    """Una vuelta del chat; si sale una propuesta, se muestra la tarjeta para confirmarla."""
    msg = (msg or "").strip()
    if not msg:
        return (gr.skip(),) * 6
    df = _df_de(raw)
    ctx = contexto_sesion(pestana=pestana, raw=raw, df=df, target=target, task=task, exclude=exclude,
                          revision=revision, receta=receta, bundle=bundle, result=result, hp=hp,
                          eval_res=eval_res, prioridad=prioridad)
    r = responder(msg, history or [], ctx, [str(c) for c in df.columns] if df is not None else [])
    history = [*(history or []), {"role": "user", "content": msg}, {"role": "assistant", "content": r["respuesta"]}]
    prop = r["propuesta"]
    if prop is None:
        return history, "", None, gr.update(), gr.update(visible=False), gr.update(visible=False)
    pedir_prioridad = prop["tipo"] == "fijar_prioridad"
    return (
        history, "", prop,
        gr.update(value=describir_propuesta(prop)),
        gr.update(visible=pedir_prioridad, value=prop.get("prioridad")),
        gr.update(visible=True),
    )


def chat_aplicar(prop, prioridad_elegida, raw, exclude, history):
    """Aplica la propuesta confirmada a los controles de la pestaña 1 (lo que el usuario ve)."""
    if not prop:
        raise gr.Error("No hay ninguna propuesta pendiente")
    skip = gr.skip()
    target_u = task_u = exclude_u = prioridad_u = skip
    reset = (skip, skip, skip)  # revisión / receta / panel del asistente de datos
    if prop["tipo"] == "elegir_objetivo":
        df = _df_de(raw)
        col = prop["columna"]
        target_u = gr.update(value=col)
        task_u = gr.update(value=dm.infer_task(df[col]))
        exclude_u = gr.update(choices=[c for c in df.columns if c != col], value=[c for c in (exclude or []) if c != col])
        reset = _ocultar_asistente()  # la revisión dependía del objetivo anterior
        hecho = f"Ahora vas a predecir «{col}». Si quieres, pulsa **Revisar con el asistente** para revisar los datos con este objetivo."
    elif prop["tipo"] == "elegir_tarea":
        task_u = gr.update(value=prop["tarea"])
        hecho = "Listo, cambié el tipo de tarea."
    elif prop["tipo"] == "excluir_columnas":
        exclude_u = gr.update(value=list(dict.fromkeys([*(exclude or []), *prop["columnas"]])))
        hecho = "Listo: " + ", ".join(f"«{c}»" for c in prop["columnas"]) + " ya no se usará(n). Lo ves en «Columnas a excluir»."
    else:
        if prioridad_elegida not in PRIORIDADES:
            raise gr.Error("Elige qué error es más grave para tu negocio")
        prioridad_u = {"prioridad": prioridad_elegida, "descripcion": PRIORIDADES[prioridad_elegida]}
        hecho = f"Anotado: {PRIORIDADES[prioridad_elegida]} Lo tendré en cuenta al recomendar cómo entrenar."
    history = [*(history or []), {"role": "assistant", "content": "✅ " + hecho}]
    return (target_u, task_u, exclude_u, prioridad_u, history, None, gr.update(visible=False), *reset)


def chat_descartar(history):
    """Descarta la propuesta pendiente del chat sin modificar la configuración actual."""
    history = [*(history or []), {"role": "assistant", "content": "De acuerdo, no cambio nada."}]
    return None, gr.update(visible=False), history


HP_FIELDS = ("lr", "batch", "epochs", "optim", "wd", "hidden", "dropout", "patience",
             "batch_norm", "scheduler", "grad_clip", "class_weights", "augment")


TAB_LABELS = {
    "home": "Inicio",
    "datos": "1 · Datos",
    "entrenar": "2 · Entrenar",
    "test": "3 · Test",
    "usar": "4 · Usar red",
    "benchmarks": "Benchmarks",
}


def _notify(msg: str) -> None:
    try:
        gr.Info(msg)
    except Exception:
        pass


def _llm_estado_ui() -> dict[str, Any]:
    from asistente import decision

    if decision.resolve_provider() != "ollama":
        return {
            "servidor": False,
            "modelo_listo": False,
            "host": decision.ollama_host(),
            "modelo": decision.ollama_model(),
        }
    return decision.ollama_estado()


def _launchpad_updates(runs_count: int | None = None) -> tuple[str, str]:
    try:
        n_saved = len(biblioteca.listar_modelos(uso_red_ui._bib_dir()))
    except Exception:
        n_saved = 0
    if runs_count is None:
        try:
            n_runs = len(_cargar_historial_corridas())
        except Exception:
            n_runs = 0
    else:
        n_runs = int(runs_count)

    hero_html = ui_theme.render_launchpad_hero(
        n_saved=n_saved,
        n_runs=n_runs,
        llm_estado=_llm_estado_ui(),
    )
    lib_badge = f"{n_saved} modelo(s) en disco" if n_saved else "Biblioteca vacía"
    hub_lib = ui_theme.render_hub_card(
        "REUTILIZAR O PREDECIR",
        "Biblioteca de modelos",
        "Abre una red entrenada en sesiones anteriores sin reentrenar: predice filas nuevas, procesa CSV por lotes o simula cambios.",
        [lib_badge, "CSV por lotes", "Simulación ¿y si…?"],
        "Cada red que entrenas se guarda automáticamente en disco y sobrevive al reinicio del contenedor.",
    )
    return hero_html, hub_lib


def _go_to_tab(tab_id: str | None, bundle, eval_res, entry_mode: str = "wizard"):
    target_id = tab_id if tab_id in TAB_LABELS else "home"
    if target_id == "entrenar" and bundle is None:
        _notify("Primero completa el paso 1: prepara los datos (80 / 10 / 10).")
        target_id = "datos"
    elif target_id == "test" and not (isinstance(eval_res, dict) and eval_res.get("headline")):
        _notify("Primero entrena un modelo en el paso 2 para evaluar en Test.")
        target_id = "entrenar" if bundle is not None else "datos"

    if target_id == "home":
        next_mode = "home"
    elif target_id in ("datos", "entrenar", "test"):
        next_mode = "wizard"
    elif target_id == "benchmarks":
        next_mode = "benchmarks"
    else:
        next_mode = entry_mode if entry_mode in ("wizard", "library") else "library"

    return gr.Tabs(selected=target_id), target_id, next_mode, TAB_LABELS[target_id]


def _sync_nav_and_missing(
    raw,
    bundle,
    result,
    eval_res,
    hp,
    active_tab: str = "home",
    entry_mode: str = "home",
    runs: list | None = None,
):
    test_ready = bool(isinstance(eval_res, dict) and eval_res.get("headline"))
    effective_tab = active_tab if active_tab in TAB_LABELS else "home"
    redirect_tabs = gr.skip()
    if effective_tab == "entrenar" and bundle is None:
        effective_tab = "datos"
        redirect_tabs = gr.Tabs(selected="datos")
    elif effective_tab == "test" and not test_ready:
        effective_tab = "entrenar" if bundle is not None else "datos"
        redirect_tabs = gr.Tabs(selected=effective_tab)

    in_wizard = effective_tab in ("datos", "entrenar", "test") or (
        effective_tab == "usar" and entry_mode == "wizard"
    )
    wiz_vis = bool(in_wizard)
    lib_vis = bool(effective_tab == "benchmarks" or (effective_tab == "usar" and not in_wizard))

    u_datos, u_ent, u_test, u_usar, _u_bench = ui_theme.step_bar_updates(
        raw, bundle, result, eval_res, hp, active_tab=effective_tab
    )

    datos_hdr = ui_theme.render_stage_header(
        "PASO 01 / 04",
        "Datos y partición anti-leakage",
        "Elige dataset, sube un archivo o busca tablas públicas; define tu objetivo y prepara Train/Val/Test (80/10/10).",
        bundle=bundle,
        eval_res=eval_res,
    )
    ent_hdr = ui_theme.render_stage_header(
        "PASO 02 / 04",
        "Entrenamiento del modelo",
        "Automático (Auto-Train) y Manual generan el mismo artefacto final usando solo Train y Validation.",
        bundle=bundle,
        eval_res=eval_res,
    )
    test_hdr = ui_theme.render_stage_header(
        "PASO 03 / 04",
        "Evaluación única en Test aislado",
        "Test nunca participó en preprocesado, entrenamiento ni Auto-Train. Aquí ves su desempeño real una sola vez.",
        bundle=bundle,
        eval_res=eval_res,
    )
    if entry_mode == "wizard":
        usar_hdr = ui_theme.render_stage_header(
            "PASO 04 / 04",
            "Usar red, biblioteca y simulación",
            "Predice casos nuevos con la red recién entrenada, procesa lotes CSV o simula «¿Qué pasaría si…?». ",
            bundle=bundle,
            eval_res=eval_res,
        )
        usar_back_upd = gr.update(value="← 3 · Test")
    else:
        usar_hdr = ui_theme.render_stage_header(
            "BIBLIOTECA",
            "Biblioteca de modelos e inferencia",
            "Carga cualquier modelo guardado en sesiones previas para hacer predicciones o simulaciones sin reentrenar.",
            show_rail=False,
        )
        usar_back_upd = gr.update(value="← Menú")

    if effective_tab == "benchmarks":
        lib_crumb = ui_theme.render_view_breadcrumb(
            "HISTORIAL", "Corridas y benchmarks", "Registro persistente y benchmarks reproducibles"
        )
    else:
        lib_crumb = ui_theme.render_view_breadcrumb(
            "BIBLIOTECA", "Modelos guardados e inferencia", "Carga redes persistentes sin volver a entrenar"
        )

    if bundle is not None:
        s = bundle.split.sizes()
        prep_ok_html = ui_theme.render_alert(
            [f"Datos listos: Train {s['train']} · Val {s['val']} · Test {s['test']} (sin data leakage)."],
            nivel="ok",
        )
    else:
        prep_ok_html = ""

    if test_ready:
        m_name, m_val = eval_res["headline"]
        m_txt = metrics.format_metric(m_name, m_val)
        origen = str((hp or {}).get("origen") or "manual")
        train_foot_html = ui_theme.render_alert(
            [f"Listo ({origen}) · {m_name} en Test = {m_txt}. Ya puedes avanzar a 3 · Test."],
            nivel="ok",
        )
        test_foot_html = ui_theme.render_alert(
            [f"Evaluación completada en Test aislado ({m_name} = {m_txt})."],
            nivel="ok",
        )
    else:
        train_foot_html = ""
        test_foot_html = ""

    lp_hero, hub_lib = _launchpad_updates(len(runs) if runs else None)

    return (
        gr.update(visible=wiz_vis),
        gr.update(visible=lib_vis),
        u_datos,
        u_ent,
        u_test,
        u_usar,
        lib_crumb,
        datos_hdr,
        ent_hdr,
        test_hdr,
        usar_hdr,
        prep_ok_html,
        gr.update(interactive=bundle is not None),
        train_foot_html,
        gr.update(interactive=test_ready),
        test_foot_html,
        usar_back_upd,
        lp_hero,
        hub_lib,
        gr.update(interactive=bundle is not None),
        gr.update(interactive=test_ready),
        redirect_tabs,
        effective_tab,
        TAB_LABELS[effective_tab],
    )


def build_demo() -> gr.Blocks:
    """Construye la aplicación Gradio completa con flujo guiado, biblioteca, benchmarks y asistente."""
    with gr.Blocks(
        title="AutoML Harness",
        theme=ui_theme.build_theme(),
        css=ui_theme.APP_CSS,
        head=ui_theme.DARK_HEAD,
    ) as demo:
        raw_state = gr.State(None)
        bundle_state = gr.State(None)
        result_state = gr.State(None)
        hp_state = gr.State(None)
        eval_state = gr.State(None)
        runs_state = gr.State([])
        intake_state = gr.State(None)
        revision_state = gr.State(None)
        receta_state = gr.State(None)
        enriq_state = gr.State(None)
        web_state = gr.State(None)
        chat_prop_state = gr.State(None)
        prioridad_state = gr.State(None)
        train_adv_state = gr.State(None)
        active_tab_state = gr.State("home")
        entry_mode_state = gr.State("home")
        tab_state = gr.State("Inicio")

        with gr.Row(visible=False, elem_classes=["chrome-bar", "step-nav"]) as wizard_chrome:
            btn_home_wiz = gr.Button("← Menú", elem_classes=["step-btn", "step-back"], scale=0)
            step_datos = gr.Button("01 Datos · Cargar", elem_classes=["step-btn", "step-missing", "step-active"])
            step_entrenar = gr.Button(
                "02 Entrenar · Completa paso 1", elem_classes=["step-btn", "step-locked"], interactive=False
            )
            step_test = gr.Button(
                "03 Test · Entrena primero", elem_classes=["step-btn", "step-locked"], interactive=False
            )
            step_usar = gr.Button("04 Usar red · Biblioteca", elem_classes=["step-btn", "step-ready"])

        with gr.Row(visible=False, elem_classes=["chrome-bar"]) as library_chrome:
            btn_home_lib = gr.Button("← Menú", elem_classes=["step-btn", "step-back"], scale=0)
            with gr.Column(scale=4):
                lib_crumb_html = gr.HTML(
                    ui_theme.render_view_breadcrumb(
                        "BIBLIOTECA", "Modelos guardados e inferencia", "Carga redes persistentes sin volver a entrenar"
                    ),
                    elem_classes=["compact-html"],
                    padding=False,
                )
            btn_lib_to_new = gr.Button("+ Entrenar nuevo", variant="primary", scale=0)

        with gr.Sidebar(position="right", open=False, width=310, label="Asistente"):
            gr.HTML(
                ui_theme.render_section_tip(
                    "Asistente",
                    "Conversa sobre tu objetivo de negocio y resultados de la sesión. "
                    "Las propuestas aparecen con botón Aplicar / Descartar y nunca tocan Test.",
                ),
                elem_classes=["tip-host"],
                padding=False,
            )
            chatbot = gr.Chatbot(value=[{"role": "assistant", "content": BIENVENIDA}], type="messages",
                                 height=410, show_label=False)
            chat_in = gr.Textbox(placeholder="Pregunta o cuéntame qué quieres lograr… (Enter envía)", show_label=False,
                                 lines=2, max_lines=5)
            chat_send = gr.Button("Enviar", variant="primary")
            with gr.Row(elem_classes=["btn-row"]):
                sug_btns = [gr.Button(s, size="sm") for s in SUGERENCIAS]
            with gr.Group(visible=False) as prop_box:
                prop_md = gr.Markdown()
                prop_prio = gr.Radio([(v, k) for k, v in PRIORIDADES.items()], label="¿Qué error es más grave para ti?",
                                     visible=False)
                with gr.Row(elem_classes=["btn-row"]):
                    prop_ok = gr.Button("Aplicar", variant="primary")
                    prop_no = gr.Button("Descartar")

        init_hero_html, init_lib_html = _launchpad_updates()

        with gr.Tabs(selected="home", elem_id="main-tabs") as main_tabs:
            with gr.Tab("Inicio", id="home") as tab_home:
                with gr.Column(elem_classes=["launchpad-shell"]):
                    launchpad_hero_html = gr.HTML(init_hero_html, elem_classes=["compact-html"], padding=False)
                    with gr.Row(elem_classes=["hub-grid"]):
                        with gr.Column(scale=1, elem_classes=["hub-card", "hub-card--train"]):
                            gr.HTML(
                                ui_theme.render_hub_card(
                                    "FLUJO GUIADO · 4 VENTANAS",
                                    "Entrenar nuevo modelo",
                                    "Recorre paso a paso Datos (80/10/10), Entrenamiento Automático o Manual, Evaluación en Test aislado y Predicción.",
                                    ["01 Datos", "02 Entrenar", "03 Test", "04 Usar red"],
                                    "Cada etapa vive en su propia ventana y se desbloquea al completar la anterior para garantizar 0 data leakage.",
                                ),
                                elem_classes=["tip-host"],
                                padding=False,
                            )
                            home_train_btn = gr.Button("Entrenar nuevo modelo →", variant="primary")
                        with gr.Column(scale=1, elem_classes=["hub-card", "hub-card--lib"]):
                            hub_lib_html = gr.HTML(init_lib_html, elem_classes=["tip-host"], padding=False)
                            home_lib_btn = gr.Button("Abrir biblioteca de modelos →", variant="secondary")
                    with gr.Row(elem_classes=["hub-footer"]):
                        home_bench_btn = gr.Button("Historial y benchmarks", variant="secondary", size="sm", scale=0)
                        gr.HTML(
                            ui_theme.render_option_tip(
                                "Asistente contextual disponible",
                                "Abre la barra lateral derecha (← en la esquina superior derecha) cuando quieras analizar tus datos, "
                                "definir prioridades de negocio o preguntar sobre tus resultados.",
                            ),
                            elem_classes=["tip-host"],
                            padding=False,
                        )

            with gr.Tab("1 · Datos", id="datos") as tab_datos:
                with gr.Column(elem_classes=["stage-window"]):
                    datos_header_html = gr.HTML(
                        ui_theme.render_stage_header(
                            "PASO 01 / 04",
                            "Datos y partición anti-leakage",
                            "Elige dataset, sube un archivo o busca tablas públicas; define tu objetivo y prepara Train/Val/Test (80/10/10).",
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.HTML(
                                ui_theme.render_option_tip(
                                    "Fuente de datos",
                                    "Dataset incluido trae ejemplos listos; Subir archivo acepta CSV/ZIP/Excel/JSON; "
                                    "Buscar en la web consulta Oxford · OWID, Banco Mundial, UCI, OpenML, Hugging Face y Wikipedia "
                                    "(marca las fuentes que quieras; si pegas una URL https:// se detecta sola).",
                                ),
                                elem_classes=["tip-host"],
                                padding=False,
                            )
                            source = gr.Radio(
                                [SOURCE_BUILTIN, SOURCE_UPLOAD, SOURCE_WEB],
                                value=SOURCE_BUILTIN,
                                label="Origen",
                                show_label=False,
                                elem_classes=["compact-radio"],
                            )
                            with gr.Row(elem_classes=["align-end"]):
                                builtin = gr.Dropdown(list(dm.BUILTIN_DATASETS), value="Iris", label="Dataset incluido", scale=3)
                                load_btn = gr.Button("Cargar", variant="secondary", scale=1)
                            upload = gr.File(label="CSV, ZIP u otros (xlsx/tsv/json…)", file_types=_upload_file_types(), visible=False)
                            with gr.Group(visible=False) as web_panel:
                                web_modo = gr.CheckboxGroup(
                                    WEB_SOURCE_CHOICES,
                                    value=WEB_SOURCE_DEFAULTS,
                                    label="Fuentes",
                                )
                                web_query = gr.Textbox(
                                    label="Tema o URL pública",
                                    placeholder="Ej. obesidad por país, diabetes, heart disease  o  https://...",
                                    lines=1,
                                )
                                web_search_btn = gr.Button("Buscar datasets públicos", variant="secondary")
                                web_status = gr.Markdown()
                                web_tables_dd = gr.Dropdown(label="Datasets encontrados", choices=[], visible=False)
                                web_preview_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                                web_import_btn = gr.Button("Importar dataset seleccionado", variant="primary", visible=False)
                            with gr.Group(visible=False) as intake_panel:
                                intake_md = gr.Markdown(visible=False)
                                intake_sheet = gr.Dropdown(label="Hoja (sheet)", choices=[], visible=False)
                                intake_edits = gr.CheckboxGroup(label="Ediciones a aplicar", choices=[], visible=False)
                                intake_extra = gr.Radio(label="Pregunta adicional", choices=[], value=None, visible=False)
                                intake_continue = gr.Button("Continuar intake", variant="primary")
                            gr.HTML(
                                ui_theme.render_option_tip(
                                    "Objetivo y tarea",
                                    "Define la columna que la red intentará predecir y si es clasificación (categorías) "
                                    "o regresión (valor numérico continuo).",
                                ),
                                elem_classes=["tip-host"],
                                padding=False,
                            )
                            with gr.Row():
                                target = gr.Dropdown(label="Variable a predecir", choices=[], visible=False, scale=1)
                                task = gr.Radio(
                                    TASK_CHOICES,
                                    value="classification",
                                    label="Tarea",
                                    scale=1,
                                    elem_classes=["compact-radio"],
                                )
                            prep_warn_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                            prep_btn = gr.Button("Preparar datos (80 / 10 / 10)", variant="primary")
                            with gr.Accordion("Columnas a excluir y revisión con asistente", open=False, elem_classes=["compact-accordion"]):
                                gr.HTML(
                                    ui_theme.render_option_tip(
                                        "Limpieza asistida",
                                        "Quita IDs, columnas vacías o fugas del futuro; el asistente analiza el dataset y propone "
                                        "reglas de limpieza antes de partir.",
                                    ),
                                    elem_classes=["tip-host"],
                                    padding=False,
                                )
                                exclude = gr.Dropdown(label="Columnas a excluir (IDs, fugas…)", multiselect=True, visible=False)
                                asist_btn = gr.Button("Revisar con el asistente", variant="secondary")
                            with gr.Accordion("Enriquecer con datos web", open=False, elem_classes=["compact-accordion"]):
                                gr.HTML(
                                    ui_theme.render_option_tip(
                                        "Scraper y relevancia externa",
                                        "Diagnostica si faltan variables predictivas y extrae datos públicos verificados por citas "
                                        "(Wikipedia o URL pública) evitando homónimos y fuga temporal.",
                                    ),
                                    elem_classes=["tip-host"],
                                    padding=False,
                                )
                                enriq_pregunta = gr.Textbox(
                                    label="Pregunta específica (opcional)",
                                    placeholder="Ej. ¿cuál es la población de cada país? Vacío = evaluar si faltan variables.",
                                    lines=2,
                                )
                                enriq_fuente = gr.Radio(
                                    [("Wikipedia pública", "wikipedia"), ("URL pública específica", "url_publica")],
                                    value="wikipedia",
                                    label="Fuente externa",
                                )
                                enriq_url = gr.Textbox(
                                    label="URL pública (http/https)",
                                    placeholder="https://...",
                                    visible=False,
                                )
                                enriq_max = gr.Slider(5, 50, value=15, step=5, label="Máx. entidades únicas a consultar")
                                enriq_diag_btn = gr.Button("Diagnosticar relevancia", variant="secondary")
                                enriq_md = gr.Markdown()
                                enriq_props = gr.CheckboxGroup(label="Variables verificadas a buscar", choices=[], visible=False)
                                enriq_run_btn = gr.Button("Buscar y agregar al dataset", variant="primary", visible=False)
                                enriq_status = gr.Markdown()
                            with gr.Accordion("Opciones de preprocesamiento", open=False, elem_classes=["compact-accordion"]):
                                gr.HTML(
                                    ui_theme.render_option_tip(
                                        "Escalado y codificación en Train",
                                        "Standard centra media 0 y desv 1; MinMax escala a [0,1]; none conserva valores crudos. "
                                        "Los duplicados se quitan antes de partir para no contaminar Test.",
                                    ),
                                    elem_classes=["tip-host"],
                                    padding=False,
                                )
                                seed = gr.Number(value=42, precision=0, label="Semilla de la partición")
                                scaling = gr.Radio(["standard", "minmax", "none"], value="standard", label="Escalado numérico")
                                max_onehot = gr.Slider(2, 50, value=10, step=1, label="Máx. categorías para one-hot (si no, ordinal)")
                                drop_dups = gr.Checkbox(value=True, label="Eliminar filas duplicadas antes de partir")
                                image_size = gr.Slider(8, 64, value=28, step=4, label="Tamaño de imagen (px)")
                        with gr.Column(scale=2):
                            with gr.Group(visible=False) as asist_panel:
                                asist_md = gr.Markdown()
                                asist_props = gr.CheckboxGroup(label="Ajustes que propone el asistente (desmarca los que no quieras)",
                                                               choices=[], visible=False)
                                asist_preguntas = [gr.Radio(choices=["Sí", "No"], visible=False) for _ in range(MAX_PREGUNTAS)]
                                asist_apply = gr.Button("Aceptar cambios", variant="primary")
                                asist_result = gr.Markdown()
                            data_info = gr.Markdown()
                            prep_md = gr.Markdown()
                            with gr.Accordion("Vista previa de datos crudos", open=True, elem_classes=["compact-accordion"]):
                                preview = gr.Dataframe(label="Vista previa", visible=False, wrap=True, elem_classes=["scroll-table"])
                            gallery = gr.Gallery(label="Muestras", columns=6, height=240, visible=False)
                            with gr.Accordion("Distribución por partición (Train / Val / Test)", open=False, elem_classes=["compact-accordion"]):
                                dist = gr.Dataframe(label="Distribución por partición")
                            with gr.Accordion("Reporte completo de limpieza y preprocesamiento", open=False, elem_classes=["compact-accordion"]):
                                report = gr.JSON()
                    with gr.Row(elem_classes=["stage-footer"]):
                        datos_back_btn = gr.Button("← Menú", variant="secondary", scale=0)
                        with gr.Column(scale=3):
                            prep_feedback_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                        datos_next_btn = gr.Button("Siguiente: 2 · Entrenar →", variant="primary", interactive=False, scale=1)

            with gr.Tab("2 · Entrenar", id="entrenar", interactive=False) as tab_entrenamiento:
                with gr.Column(elem_classes=["stage-window"]):
                    entrenar_header_html = gr.HTML(
                        ui_theme.render_stage_header(
                            "PASO 02 / 04",
                            "Entrenamiento del modelo",
                            "Automático (Auto-Train) y Manual generan el mismo artefacto final usando solo Train y Validation.",
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    gr.HTML(
                        ui_theme.render_option_tip(
                            "Modo de entrenamiento (mutuamente excluyente)",
                            "Automático (Auto-Train) explora hiperparámetros por rondas y reentrena al ganador. "
                            "Manual fija tú mismo arquitectura, learning rate y regularización.",
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    train_mode = gr.Radio(
                        [("Automático · Auto-Train (recomendado)", "auto"), ("Manual · Ajustar hiperparámetros", "manual")],
                        value="auto",
                        show_label=False,
                    )

                    with gr.Column(visible=True) as auto_mode_group:
                        auto_prio_md = gr.Markdown(_prioridad_md(None))
                        with gr.Row():
                            with gr.Column(scale=1):
                                with gr.Row(elem_classes=["btn-row"]):
                                    search_btn = gr.Button("Ejecutar Auto-Train", variant="primary")
                                    search_stop = gr.Button("Detener", variant="stop")
                                auto_warn_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                                gr.HTML(
                                    ui_theme.render_option_tip(
                                        "Presupuesto de búsqueda",
                                        "Intentos controla cuántas arquitecturas/configuraciones compiten en Validation; "
                                        "reentrenamiento final da épocas extra al ganador antes de evaluar Test.",
                                    ),
                                    elem_classes=["tip-host"],
                                    padding=False,
                                )
                                n_trials = gr.Slider(2, 50, value=10, step=1, label="Intentos")
                                search_epochs = gr.Slider(5, 200, value=25, step=1, label="Épocas máximas por intento")
                                retrain_epochs = gr.Slider(
                                    0, 200, value=60, step=5,
                                    label="Épocas de reentrenamiento final del ganador (0 = sin reentrenar)",
                                )
                                with gr.Accordion("Opciones avanzadas de Auto-Train", open=False, elem_classes=["compact-accordion"]):
                                    auto_mode = gr.Checkbox(
                                        value=True,
                                        label="Auto-Train inteligente (usa prioridad del chat, detecta desbalance, prueba pesos y reentrena ganador)",
                                    )
                                    search_patience = gr.Slider(2, 30, value=8, step=1, label="Paciencia de Early Stopping")
                                    search_seed = gr.Number(value=0, precision=0, label="Semilla del sorteo")
                                    search_cw = gr.Checkbox(value=False, label="Pesos por clase en todos los intentos")
                                    search_aug = gr.Checkbox(value=False, label="Data augmentation en todos los intentos (imágenes)")
                            with gr.Column(scale=2):
                                search_status = gr.Markdown("Pulsa **Ejecutar Auto-Train** para buscar y entrenar el mejor modelo.")
                                with gr.Accordion("Tabla de intentos (mejor primero)", open=True, elem_classes=["compact-accordion"]):
                                    search_table = gr.Dataframe(
                                        pd.DataFrame(columns=busqueda.TRIAL_COLUMNS),
                                        label="Intentos (mejor primero)",
                                        wrap=True,
                                        elem_classes=["scroll-table"],
                                    )
                                with gr.Accordion("Impacto de hiperparámetros en Validation", open=False, elem_classes=["compact-accordion"]):
                                    search_sens_table = gr.Dataframe(
                                        pd.DataFrame(columns=busqueda.SENSITIVITY_COLUMNS),
                                        label="Impacto de hiperparámetros en Validation (>= 3 intentos)",
                                        wrap=True,
                                        interactive=False,
                                    )

                    with gr.Column(visible=False) as manual_mode_group:
                        with gr.Group(visible=False) as train_adv_box:
                            train_adv_md = gr.Markdown()
                            with gr.Row(elem_classes=["btn-row"]):
                                train_adv_ok = gr.Button("Aplicar configuración", variant="primary")
                                train_adv_no = gr.Button("Descartar")
                        with gr.Row():
                            with gr.Column(scale=1):
                                with gr.Row(elem_classes=["btn-row"]):
                                    train_btn = gr.Button("Entrenar", variant="primary")
                                    stop_btn = gr.Button("Detener", variant="stop")
                                adv_btn = gr.Button("Sugerir configuración con el asistente", variant="secondary")
                                train_warn_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                                gr.HTML(
                                    ui_theme.render_option_tip(
                                        "Hiperparámetros principales",
                                        "Learning rate ajusta el tamaño de paso; Batch size controla estabilidad/velocidad; "
                                        "Capas ocultas define neuronas por capa (ej. 64, 32).",
                                    ),
                                    elem_classes=["tip-host"],
                                    padding=False,
                                )
                                lr = gr.Number(value=DEFAULT_HPARAMS["learning_rate"], label="Learning rate")
                                batch = gr.Dropdown([8, 16, 32, 64, 128, 256], value=DEFAULT_HPARAMS["batch_size"], label="Batch size")
                                epochs = gr.Slider(1, 300, value=DEFAULT_HPARAMS["epochs"], step=1, label="Épocas máximas")
                                hidden = gr.Textbox(value="64, 32", label="Capas ocultas (neuronas por capa)")
                                with gr.Accordion("Optimizador y regularización", open=False, elem_classes=["compact-accordion"]):
                                    gr.HTML(
                                        ui_theme.render_option_tip(
                                            "Regularización",
                                            "Dropout apaga neuronas al azar para evitar memorización; Weight decay penaliza "
                                            "pesos grandes; Paciencia detiene si Validation deja de mejorar.",
                                        ),
                                        elem_classes=["tip-host"],
                                        padding=False,
                                    )
                                    optim = gr.Radio(["adam", "sgd"], value=DEFAULT_HPARAMS["optimizer"], label="Optimizador")
                                    dropout = gr.Slider(0.0, 0.7, value=DEFAULT_HPARAMS["dropout"], step=0.05, label="Dropout")
                                    wd = gr.Number(value=DEFAULT_HPARAMS["weight_decay"], label="Weight decay (L2)")
                                    patience = gr.Slider(1, 50, value=DEFAULT_HPARAMS["patience"], step=1, label="Paciencia de Early Stopping")
                                    train_seed = gr.Number(value=42, precision=0, label="Semilla de entrenamiento")
                                with gr.Accordion("Mejoras de entrenamiento", open=False, elem_classes=["compact-accordion"]):
                                    gr.HTML(
                                        ui_theme.render_option_tip(
                                            "Estabilidad y desbalance",
                                            "BatchNorm normaliza activaciones entre capas; ReduceLROnPlateau reduce el paso si "
                                            "Validation se estanca; Pesos por clase compensa clases minoritarias.",
                                        ),
                                        elem_classes=["tip-host"],
                                        padding=False,
                                    )
                                    bn_box = gr.Checkbox(value=False, label="BatchNorm (estabiliza y acelera)")
                                    sched_box = gr.Checkbox(value=False, label="Bajar learning rate si Val se estanca (ReduceLROnPlateau)")
                                    clip_num = gr.Number(value=0.0, label="Recorte de gradiente (norma máx.; 0 = apagado)")
                                    cw_box = gr.Checkbox(value=False, label="Pesos por clase (clases desbalanceadas)")
                                    aug_box = gr.Checkbox(value=False, label="Data augmentation (solo imágenes, solo Train)")
                            with gr.Column(scale=2):
                                loss_plot = gr.LinePlot(
                                    None, x="epoca", y="perdida", color="curva",
                                    title="Pérdida: Train vs Validación", x_title="Época", y_title="Pérdida", height=320,
                                )
                                train_status = gr.Markdown("Ajusta los parámetros y pulsa **Entrenar**.")
                    with gr.Row(elem_classes=["stage-footer"]):
                        ent_back_btn = gr.Button("← 1 · Datos", variant="secondary", scale=0)
                        with gr.Column(scale=3):
                            train_footer_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                        ent_next_btn = gr.Button("Siguiente: 3 · Test →", variant="primary", interactive=False, scale=1)

            with gr.Tab("3 · Test", id="test", interactive=False) as tab_evaluacion:
                with gr.Column(elem_classes=["stage-window"]):
                    test_header_html = gr.HTML(
                        ui_theme.render_stage_header(
                            "PASO 03 / 04",
                            "Evaluación única en Test aislado",
                            "Test nunca participó en preprocesado, entrenamiento ni Auto-Train. Aquí ves su desempeño real una sola vez.",
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    test_md = gr.Markdown("Las métricas aparecen al terminar el entrenamiento.")
                    gr.HTML(
                        ui_theme.render_option_tip(
                            "Lectura de métricas",
                            "En clasificación, Accuracy (0–100 %, más cerca de 100 % es mejor) mide el porcentaje de aciertos y "
                            "F1 macro (0–1) equilibra clases desbalanceadas. En regresión, RMSE más bajo es mejor y R² más cerca de 1 es mejor. "
                            "El archivo .pt contiene los pesos del mejor epoch en Validation.",
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    with gr.Row():
                        test_table = gr.Dataframe(label="Métricas", scale=1)
                        ckpt_file = gr.File(label="Mejor checkpoint (.pt)", scale=1)
                    with gr.Accordion("Detalle visual (matriz de confusión, clases y dispersión)", open=True, elem_classes=["compact-accordion"]):
                        confusion = gr.Dataframe(label="Matriz de confusión (filas = real, columnas = predicho)", visible=False)
                        per_class = gr.Dataframe(label="Métricas por clase", visible=False)
                        scatter = gr.ScatterPlot(
                            None, x="real", y="predicho",
                            title="Predicho vs real (Test)", height=320, visible=False,
                        )
                    with gr.Accordion("Exportar resultados (JSON + CSV)", open=False, elem_classes=["compact-accordion"]):
                        export_btn = gr.Button("Exportar resultados (JSON + CSV)")
                        export_files = gr.File(label="Resultados", file_count="multiple")
                    with gr.Row(elem_classes=["stage-footer"]):
                        test_back_btn = gr.Button("← 2 · Entrenar", variant="secondary", scale=0)
                        with gr.Column(scale=3):
                            test_footer_html = gr.HTML("", elem_classes=["compact-html"], padding=False)
                        test_next_btn = gr.Button("Siguiente: 4 · Usar red →", variant="primary", scale=1)

            with gr.Tab("4 · Usar red", id="usar") as tab_inferencia:
                with gr.Column(elem_classes=["stage-window"]):
                    usar_header_html = gr.HTML(
                        ui_theme.render_stage_header(
                            "BIBLIOTECA",
                            "Biblioteca de modelos e inferencia",
                            "Carga cualquier modelo guardado en sesiones previas o usa la red recién entrenada para predecir y simular.",
                            show_rail=False,
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    _, uso_sync_fn, uso_sync_outputs, uso_gancho = uso_red_ui.construir(
                        bundle_state, result_state, engine, extra=preguntas_ui.construir, return_sync=True
                    )
                    with gr.Accordion("Inspeccionar ejemplos del conjunto Test", open=False, elem_classes=["compact-accordion"]):
                        with gr.Row():
                            with gr.Column(scale=1):
                                sample_idx = gr.Number(value=0, precision=0, label="Índice del ejemplo de Test")
                                with gr.Row(elem_classes=["btn-row"]):
                                    show_btn = gr.Button("Predecir ejemplo")
                                    rand_btn = gr.Button("Ejemplo aleatorio")
                                sample_img = gr.Image(label="Imagen", visible=False, height=220)
                                sample_row = gr.Dataframe(label="Features (crudas)", visible=False, wrap=True, elem_classes=["scroll-table"])
                            with gr.Column(scale=1):
                                sample_md = gr.Markdown()
                                sample_label = gr.Label(label="Probabilidades", num_top_classes=5, visible=False)
                    with gr.Row(elem_classes=["stage-footer"]):
                        usar_back_btn = gr.Button("← Menú", variant="secondary", scale=0)
                        with gr.Column(scale=3):
                            gr.HTML("", elem_classes=["compact-html"], padding=False)
                        usar_new_btn = gr.Button("+ Entrenar nuevo modelo", variant="primary", scale=1)

            with gr.Tab("Benchmarks", id="benchmarks") as tab_benchmarks:
                with gr.Column(elem_classes=["stage-window"]):
                    gr.HTML(
                        ui_theme.render_stage_header(
                            "HISTORIAL",
                            "Corridas guardadas y benchmarks",
                            "Registro persistente de modelos entrenados en este proyecto junto con los benchmarks reproducibles.",
                            show_rail=False,
                        ),
                        elem_classes=["tip-host"],
                        padding=False,
                    )
                    with gr.Accordion("Historial de corridas del proyecto", open=True, elem_classes=["compact-accordion"]):
                        runs_table = gr.Dataframe(pd.DataFrame(columns=RUN_COLUMNS), wrap=True, elem_classes=["scroll-table"])
                    with gr.Accordion("Benchmarks de referencia (scripts/benchmark.py y benchmark_automl.py)", open=False, elem_classes=["compact-accordion"]):
                        saved_bench = gr.Markdown(load_saved_benchmarks())
                    with gr.Row(elem_classes=["stage-footer"]):
                        bench_back_btn = gr.Button("← Menú", variant="secondary", scale=0)

        # ----------------------------- eventos -----------------------------
        step_btns = [step_datos, step_entrenar, step_test, step_usar]
        nav_inputs = [
            raw_state, bundle_state, result_state, eval_state, hp_state,
            active_tab_state, entry_mode_state, runs_state,
        ]
        nav_outputs = [
            wizard_chrome,
            library_chrome,
            *step_btns,
            lib_crumb_html,
            datos_header_html,
            entrenar_header_html,
            test_header_html,
            usar_header_html,
            prep_feedback_html,
            datos_next_btn,
            train_footer_html,
            ent_next_btn,
            test_footer_html,
            usar_back_btn,
            launchpad_hero_html,
            hub_lib_html,
            tab_entrenamiento,
            tab_evaluacion,
            main_tabs,
            active_tab_state,
            tab_state,
        ]
        nav_dest = [main_tabs, active_tab_state, entry_mode_state, tab_state]

        def _usar_back(mode, b, ev):
            if mode == "wizard":
                return _go_to_tab("test", b, ev, "wizard")
            return _go_to_tab("home", b, ev, "home")

        for btn, tid, force_mode in (
            (btn_home_wiz, "home", "home"),
            (btn_home_lib, "home", "home"),
            (datos_back_btn, "home", "home"),
            (bench_back_btn, "home", "home"),
            (home_train_btn, "datos", "wizard"),
            (btn_lib_to_new, "datos", "wizard"),
            (usar_new_btn, "datos", "wizard"),
            (home_bench_btn, "benchmarks", "benchmarks"),
            (step_datos, "datos", "wizard"),
            (step_entrenar, "entrenar", "wizard"),
            (step_test, "test", "wizard"),
            (step_usar, "usar", "wizard"),
            (datos_next_btn, "entrenar", "wizard"),
            (ent_back_btn, "datos", "wizard"),
            (ent_next_btn, "test", "wizard"),
            (test_back_btn, "entrenar", "wizard"),
            (test_next_btn, "usar", "wizard"),
        ):
            btn.click(
                lambda b, ev, dest=tid, m=force_mode: _go_to_tab(dest, b, ev, m),
                [bundle_state, eval_state],
                nav_dest,
            ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)

        lib_ev = home_lib_btn.click(
            lambda b, ev: _go_to_tab("usar", b, ev, "library"),
            [bundle_state, eval_state],
            nav_dest,
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)
        if getattr(uso_sync_fn, "refresh_bib", None):
            lib_ev.then(*uso_sync_fn.refresh_bib)

        usar_back_btn.click(
            _usar_back,
            [entry_mode_state, bundle_state, eval_state],
            nav_dest,
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)

        train_mode.change(
            lambda m: (gr.update(visible=m == "auto"), gr.update(visible=m == "manual")),
            train_mode,
            [auto_mode_group, manual_mode_group],
        )

        source.change(
            lambda s: (
                gr.update(visible=s == SOURCE_BUILTIN),
                gr.update(visible=s == SOURCE_UPLOAD),
                gr.update(visible=s != SOURCE_WEB),
                gr.update(visible=s == SOURCE_WEB),
            ),
            source,
            [builtin, upload, load_btn, web_panel],
        )
        load_outputs = [
            raw_state, preview, gallery, target, task, exclude, data_info,
            intake_state, intake_md, intake_sheet, intake_edits, intake_extra, intake_panel,
        ]
        improvements = [bn_box, sched_box, clip_num, cw_box, aug_box]
        hp_outputs = [lr, batch, epochs, optim, wd, hidden, dropout, patience, *improvements]
        asist_reset = [revision_state, receta_state, asist_panel]
        enriq_reset = [enriq_state, enriq_md, enriq_props, enriq_run_btn, enriq_status]
        web_reset = [web_state, web_status, web_tables_dd, web_import_btn]

        # Al cambiar de dataset, la prioridad, el modelo y los reportes anteriores dejan de valer.
        stale_outputs = [
            prioridad_state, chat_prop_state, prop_box, auto_prio_md,
            train_adv_state, train_adv_box,
            bundle_state, result_state, hp_state, eval_state,
            prep_md, report, dist,
            test_md, test_table, confusion, per_class, scatter, ckpt_file,
        ]

        def _reset_session():
            oculto = gr.update(value=None, visible=False)
            return (
                None, None, gr.update(visible=False), _prioridad_md(None),
                None, gr.update(visible=False),
                None, None, None, None,
                "", None, None,
                "Las métricas aparecen al terminar el entrenamiento.", None, oculto, oculto, oculto, None,
            )

        for trigger in (load_btn.click, builtin.change, upload.upload):
            trigger(load_source, [source, builtin, upload], load_outputs).then(
                apply_preset, [source, builtin], hp_outputs
            ).then(_ocultar_asistente, None, asist_reset).then(
                _ocultar_enriquecimiento, None, enriq_reset
            ).then(_reset_session, None, stale_outputs).then(
                _sync_nav_and_missing, nav_inputs, nav_outputs
            )

        web_search_btn.click(buscar_web_ui, [web_modo, web_query], web_reset).then(
            _web_preview_html, [web_state, web_tables_dd, web_query], web_preview_html
        )
        web_tables_dd.change(_web_preview_html, [web_state, web_tables_dd, web_query], web_preview_html)
        web_import_btn.click(
            importar_tabla_web_ui,
            [web_state, web_tables_dd],
            load_outputs,
        ).then(_ocultar_asistente, None, asist_reset).then(
            _ocultar_enriquecimiento, None, enriq_reset
        ).then(_reset_session, None, stale_outputs).then(
            _sync_nav_and_missing, nav_inputs, nav_outputs
        )

        intake_continue.click(
            continue_intake,
            [intake_state, intake_sheet, intake_edits, intake_extra],
            load_outputs,
        ).then(_ocultar_asistente, None, asist_reset).then(
            _ocultar_enriquecimiento, None, enriq_reset
        ).then(
            lambda: (None, gr.update(visible=False)), None, [train_adv_state, train_adv_box]
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)

        enriq_fuente.change(lambda f: gr.update(visible=f == "url_publica"), enriq_fuente, enriq_url)
        enriq_diag_btn.click(
            diagnosticar_enriquecimiento_ui,
            [raw_state, target, exclude, enriq_pregunta],
            [enriq_state, enriq_md, enriq_props, enriq_run_btn, enriq_status],
        )
        enriq_run_btn.click(
            ejecutar_enriquecimiento_ui,
            [raw_state, target, exclude, enriq_state, enriq_props, enriq_fuente, enriq_url, enriq_max],
            [raw_state, preview, target, exclude, data_info, enriq_status, *asist_reset],
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)

        # Advertencias en vivo al mover controles con posibles efectos adversos
        for ctrl in (scaling, max_onehot, drop_dups):
            ctrl.change(
                lambda s, m, d: ui_theme.render_alert(ui_theme.advertencias_preprocesamiento(s, m, d), nivel="warn"),
                [scaling, max_onehot, drop_dups],
                prep_warn_html,
            )

        train_warn_inputs = [bundle_state, lr, batch, epochs, hidden, dropout, wd, patience, bn_box, cw_box, aug_box]
        _eval_train_warn = lambda *a: ui_theme.render_alert(ui_theme.advertencias_entrenamiento(*a), nivel="warn")
        for ctrl in (lr, batch, epochs, hidden, dropout, wd, patience, bn_box, cw_box, aug_box):
            ctrl.change(_eval_train_warn, train_warn_inputs, train_warn_html)

        auto_warn_inputs = [n_trials, search_epochs, retrain_epochs, auto_mode]
        _eval_auto_warn = lambda *a: ui_theme.render_alert(ui_theme.advertencias_autotrain(*a), nivel="warn")
        for ctrl in auto_warn_inputs:
            ctrl.change(_eval_auto_warn, auto_warn_inputs, auto_warn_html)

        target.input(suggest_task, [raw_state, target], [task, exclude]).then(_ocultar_asistente, None, asist_reset)
        asist_btn.click(
            revisar_datos,
            [raw_state, target],
            [revision_state, asist_md, asist_props, *asist_preguntas, asist_panel, asist_result],
        )
        asist_apply.click(
            aplicar_asistente,
            [raw_state, revision_state, exclude, asist_props, *asist_preguntas],
            [receta_state, exclude, asist_result],
        )
        prep_btn.click(
            prepare_data,
            [raw_state, target, task, exclude, seed, image_size, max_onehot, scaling, drop_dups, receta_state],
            [bundle_state, prep_md, report, dist],
        ).then(
            lambda b: (
                ("Datos preparados — ajusta y pulsa **Entrenar**.", "Datos preparados — pulsa **Ejecutar Auto-Train**.")
                if b is not None
                else (gr.skip(), gr.skip())
            ),
            bundle_state,
            [train_status, search_status],
        ).then(_eval_train_warn, train_warn_inputs, train_warn_html).then(
            _sync_nav_and_missing, nav_inputs, nav_outputs
        ).then(
            lambda b: _notify("Datos preparados (80 / 10 / 10). Ya puedes continuar a 2 · Entrenar.")
            if b is not None
            else None,
            bundle_state,
            None,
        )

        adv_btn.click(
            sugerir_entrenamiento,
            [bundle_state, prioridad_state],
            [train_adv_state, train_adv_md, train_adv_box],
        )
        train_adv_ok.click(
            aplicar_consejo_entrenamiento,
            [train_adv_state],
            [*hp_outputs, train_adv_state, train_adv_box, train_status],
        ).then(_eval_train_warn, train_warn_inputs, train_warn_html)
        train_adv_no.click(
            descartar_consejo_entrenamiento,
            None,
            [train_adv_state, train_adv_box],
        )
        eval_inputs = [bundle_state, result_state, hp_state, runs_state]
        eval_outputs = [eval_state, test_md, test_table, confusion, per_class, scatter, ckpt_file, runs_state, runs_table]
        train_ev = train_btn.click(
            run_training,
            [bundle_state, lr, batch, epochs, optim, wd, hidden, dropout, patience, train_seed, *improvements],
            [loss_plot, train_status, result_state, hp_state],
        ).then(evaluate, eval_inputs, eval_outputs).then(
            uso_sync_fn, [bundle_state, result_state, hp_state], uso_sync_outputs
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs).then(
            lambda ev: _notify("Entrenamiento y evaluación en Test listos. Ya puedes revisar 3 · Test.")
            if ev
            else None,
            eval_state,
            None,
        )
        if uso_gancho:
            train_ev.then(*uso_gancho)
        stop_btn.click(stop_training, None, None)

        search_ev = search_btn.click(
            run_search,
            [bundle_state, n_trials, search_epochs, search_patience, search_seed, train_seed,
             search_cw, search_aug, prioridad_state, auto_mode, retrain_epochs],
            [search_table, search_status, *hp_outputs, result_state, hp_state],
        ).then(busqueda.sensitivity_from_table, search_table, search_sens_table).then(
            evaluate, eval_inputs, eval_outputs
        ).then(
            uso_sync_fn, [bundle_state, result_state, hp_state], uso_sync_outputs
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs).then(
            lambda ev: _notify("Auto-Train y evaluación en Test listos. Ya puedes revisar 3 · Test.")
            if ev
            else None,
            eval_state,
            None,
        )
        if uso_gancho:
            search_ev.then(*uso_gancho)
        search_stop.click(stop_training, None, None)

        export_btn.click(export_results, [bundle_state, result_state, hp_state, eval_state, runs_state], export_files)
        sample_outputs = [sample_img, sample_row, sample_md, sample_label]
        show_btn.click(show_sample, [bundle_state, eval_state, sample_idx], sample_outputs)
        rand_btn.click(random_index, bundle_state, sample_idx).then(
            show_sample, [bundle_state, eval_state, sample_idx], sample_outputs
        )
        chat_inputs = [chat_in, chatbot, raw_state, target, task, exclude, revision_state, receta_state, bundle_state,
                       result_state, hp_state, eval_state, prioridad_state, tab_state]
        chat_outputs = [chatbot, chat_in, chat_prop_state, prop_md, prop_prio, prop_box]
        chat_send.click(chat_enviar, chat_inputs, chat_outputs)
        chat_in.submit(chat_enviar, chat_inputs, chat_outputs)
        for b, texto in zip(sug_btns, SUGERENCIAS):
            b.click(lambda t=texto: t, None, chat_in).then(chat_enviar, chat_inputs, chat_outputs)
        prop_ok.click(
            chat_aplicar,
            [chat_prop_state, prop_prio, raw_state, exclude, chatbot],
            [target, task, exclude, prioridad_state, chatbot, chat_prop_state, prop_box, *asist_reset],
        ).then(_prioridad_md, prioridad_state, auto_prio_md)
        prop_no.click(chat_descartar, chatbot, [chat_prop_state, prop_box, chatbot])

        demo.load(load_source, [source, builtin, upload], load_outputs).then(
            apply_preset, [source, builtin], hp_outputs
        ).then(_sync_nav_and_missing, nav_inputs, nav_outputs)
        demo.load(lambda: load_saved_benchmarks(), None, saved_bench)
        demo.load(
            lambda: (hist := _cargar_historial_corridas(), pd.DataFrame(hist, columns=RUN_COLUMNS)),
            None,
            [runs_state, runs_table],
        )
        if getattr(uso_sync_fn, "refresh_bib", None):
            demo.load(*uso_sync_fn.refresh_bib)
        if uso_gancho:
            demo.load(*uso_gancho)
    return demo


if __name__ == "__main__":
    build_demo().queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[str(CHECKPOINT_DIR)],
    )
