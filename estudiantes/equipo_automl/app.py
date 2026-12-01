"""AutoML Harness — interfaz Gradio (Integrante 3).

Flujo: 1) Datos → 2) Entrenamiento (curvas en vivo) → 3) Evaluación en Test → 4) Inferencia,
más una pestaña de Benchmarks con el historial de corridas.

    python app.py          # http://127.0.0.1:7860
"""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

import data_manager as dm
import metrics
from presets import DEFAULT_HPARAMS, PRESETS, load_engine, parse_hidden_layers

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "resultados"
SOURCE_BUILTIN, SOURCE_UPLOAD = "Dataset incluido", "Subir archivo"
TASK_CHOICES = [("Clasificación", "classification"), ("Regresión", "regression")]
RUN_COLUMNS = [
    "hora", "dataset", "tarea", "lr", "batch", "optim", "capas", "dropout", "L2",
    "épocas", "mejor época", "early stop", "métrica test", "valor",
]

_STOP_EVENTS: dict[str, threading.Event] = {}
_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = load_engine()
    return _ENGINE


# ---------------------------------------------------------------------------
# 1 · Datos
# ---------------------------------------------------------------------------


def load_source(source_type: str, builtin_name: str, upload: Any):
    """Lee la fuente elegida y muestra una vista previa; todavía no parte ni preprocesa nada."""
    if source_type == SOURCE_BUILTIN:
        spec = dm.BUILTIN_DATASETS[builtin_name]
        path, name, kind = spec["path"], builtin_name, spec["kind"]
        default_target, default_task = spec["target"], spec["task"]
    else:
        if upload is None:
            raise gr.Error("Sube un CSV o un ZIP de imágenes (<clase>/<imagen>)")
        path = Path(upload if isinstance(upload, str) else upload.name)
        name = path.name
        kind = "image" if path.suffix.lower() == ".zip" else "tabular"
        default_target = default_task = None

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
        return (
            raw,
            gr.update(value=None, visible=False),
            gr.update(value=gallery, visible=True),
            gr.update(choices=[], value=None, visible=False),
            gr.update(value="classification", interactive=False),
            gr.update(choices=[], value=[], visible=False),
            info,
        )

    df = dm.read_csv(path)
    target = default_target if default_target in df.columns else df.columns[-1]
    task = default_task or dm.infer_task(df[target])
    raw = {"kind": "tabular", "path": str(path), "name": name}
    nulls = int(df.isna().sum().sum())
    info = f"**{name}** · {len(df)} filas × {df.shape[1]} columnas · {nulls} valores nulos"
    return (
        raw,
        gr.update(value=df.head(15), visible=True),
        gr.update(value=None, visible=False),
        gr.update(choices=list(df.columns), value=target, visible=True),
        gr.update(value=task, interactive=True),
        gr.update(choices=[c for c in df.columns if c != target], value=[], visible=True),
        info,
    )


def suggest_task(raw: dict | None, target: str):
    if not raw or raw.get("kind") != "tabular" or not target:
        return gr.skip(), gr.skip()
    df = dm.read_csv(raw["path"])
    return gr.update(value=dm.infer_task(df[target])), gr.update(choices=[c for c in df.columns if c != target], value=[])


def prepare_data(raw, target, task, exclude, seed, image_size, max_onehot, scaling, drop_duplicates):
    if not raw:
        raise gr.Error("Primero carga un dataset")
    try:
        if raw["kind"] == "image":
            bundle = dm.prepare_images(raw["path"], image_size=int(image_size), seed=int(seed))
        else:
            bundle = dm.prepare_tabular(
                dm.read_csv(raw["path"]),
                target,
                task=task,
                seed=int(seed),
                exclude_columns=exclude or (),
                max_onehot=int(max_onehot),
                scaling=scaling,
                drop_duplicates=bool(drop_duplicates),
            )
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc)) from exc
    bundle.report["dataset"] = raw["name"]

    sizes = bundle.split.sizes()
    leak = bundle.report["leakage"]
    md = (
        f"### {raw['name']} listo\n"
        f"- Tarea: **{dict((v, k) for k, v in TASK_CHOICES)[bundle.task]}** · entrada `{list(bundle.input_shape)}` · "
        f"salidas **{bundle.n_outputs}**\n"
        f"- Partición (semilla {bundle.seed}): Train **{sizes['train']}** · Val **{sizes['val']}** · "
        f"Test **{sizes['test']}**\n"
        f"- Sin data leakage: particiones disjuntas ✅ · estadísticos ajustados solo con las "
        f"{leak['filas_usadas_para_ajustar']} filas de Train ✅"
    )
    return bundle, md, bundle.report, split_distribution(bundle)


def split_distribution(bundle: dm.DataBundle) -> pd.DataFrame:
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
    hp = PRESETS.get(builtin_name, DEFAULT_HPARAMS) if source_type == SOURCE_BUILTIN else DEFAULT_HPARAMS
    return (
        hp["learning_rate"], hp["batch_size"], hp["epochs"], hp["optimizer"], hp["weight_decay"],
        ", ".join(map(str, hp["hidden_layers"])), hp["dropout"], hp["patience"],
    )


# ---------------------------------------------------------------------------
# 2 · Entrenamiento
# ---------------------------------------------------------------------------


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
    if not history:
        return "⏳ Preparando el entrenamiento…"
    last = history[-1]
    best = min(history, key=lambda h: h.val_loss)
    metric_name = "accuracy val" if task == "classification" else "RMSE val (estandarizado)"
    lines = [
        f"**Época {last.epoch}/{max_epochs}** · train loss `{last.train_loss:.4f}` · val loss `{last.val_loss:.4f}` · "
        f"{metric_name} `{last.val_metric:.4f}`",
        f"Mejor época hasta ahora: **{best.epoch}** (val loss `{best.val_loss:.4f}`)",
    ]
    if done and result is not None:
        why = "Early Stopping: la pérdida de validación dejó de mejorar" if result.stopped_early else "se completaron las épocas"
        lines.append(f"✅ Terminado ({why}). Se restauraron los pesos de la época **{result.best_epoch}**.")
    return "\n\n".join(lines)


def run_training(bundle, lr, batch_size, epochs, optimizer, weight_decay, hidden, dropout, patience, seed,
                 request: gr.Request):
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
            "⚠️ **El motor de entrenamiento todavía no está implementado** "
            f"(`trainer_engine.py`, Integrante 2): {outcome['error']}"
        )
        yield loss_frame(history), msg, None, None
        return
    if "error" in outcome:
        raise gr.Error(f"Error durante el entrenamiento: {outcome['error']}")
    result = outcome["result"]
    hp = {k: v for k, v in asdict(config).items() if k != "checkpoint_path"}
    yield (
        loss_frame(result.history),
        status_text(result.history, config.epochs, bundle.task, done=True, result=result),
        result,
        hp,
    )


def stop_training(request: gr.Request):
    session = getattr(request, "session_hash", None) or "local"
    if session in _STOP_EVENTS:
        _STOP_EVENTS[session].set()
        gr.Info("Se detendrá al terminar la época actual")


# ---------------------------------------------------------------------------
# 3 · Evaluación en Test  ·  Benchmarks
# ---------------------------------------------------------------------------


def evaluate(bundle, result, hp, runs):
    n_out = 9
    if bundle is None or result is None:
        return (gr.skip(),) * n_out
    res = metrics.evaluate_test(engine(), result.model, bundle)
    name, value = res["headline"]
    is_clf = bundle.task == "classification"
    headline = (
        f"### Test Set aislado ({res['n_test']} ejemplos) · {name} = **{value:.4f}**\n"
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
        "épocas": len(result.history),
        "mejor época": result.best_epoch,
        "early stop": "sí" if result.stopped_early else "no",
        "métrica test": name,
        "valor": round(value, 4),
    }
    runs = [*(runs or []), run]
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


def load_saved_benchmarks() -> str:
    path = RESULTS_DIR / "benchmarks.md"
    if path.exists():
        return path.read_text()
    return "_Aún no hay benchmarks guardados. Genéralos con `python scripts/benchmark.py`._"


# ---------------------------------------------------------------------------
# 4 · Inferencia
# ---------------------------------------------------------------------------


def show_sample(bundle, eval_res, idx):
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
        mark = "✅" if pred == true else "❌"
        md = f"Ejemplo **{idx + 1}/{n}** del Test Set · real: **{true}** · predicho: **{pred}** {mark}"
        label = gr.update(value={c: float(p) for c, p in zip(bundle.class_names, probs)}, visible=True)
    else:
        true, pred = eval_res["y_true"][idx], eval_res["y_pred"][idx]
        md = f"Ejemplo **{idx + 1}/{n}** del Test Set · real: **{true:.3f}** · predicho: **{pred:.3f}** (error {pred - true:+.3f})"
        label = gr.update(visible=False)
    return img, row, md, label


def random_index(bundle):
    if bundle is None:
        raise gr.Error("Prepara los datos primero")
    return int(np.random.default_rng().integers(len(bundle.y_test)))


def predict_upload(bundle, result, image):
    if bundle is None or result is None:
        raise gr.Error("Entrena un modelo primero")
    if bundle.kind != "image":
        raise gr.Error("La predicción con imagen propia solo aplica a datasets de imágenes")
    if image is None:
        raise gr.Error("Sube una imagen")
    pre = bundle.preprocessor
    x = dm.load_images([Path(image)], pre.image_size, pre.mode)
    probs = engine().predict(result.model, pre.transform(x), bundle.task)[0]
    return {c: float(p) for c, p in zip(bundle.class_names, probs)}


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------

INTRO = """
# AutoML Harness
Sube un dataset tabular (CSV) o de imágenes (ZIP con `<clase>/<imagen>`), elige qué predecir y
ajusta los hiperparámetros: la herramienta preprocesa **sin data leakage**, entrena una red
neuronal en PyTorch con retropropagación y **Early Stopping**, y evalúa sobre un **Test Set aislado**.
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="AutoML Harness", theme=gr.themes.Soft()) as demo:
        raw_state = gr.State(None)
        bundle_state = gr.State(None)
        result_state = gr.State(None)
        hp_state = gr.State(None)
        eval_state = gr.State(None)
        runs_state = gr.State([])

        gr.Markdown(INTRO)

        with gr.Tab("1 · Datos"):
            with gr.Row():
                with gr.Column(scale=1):
                    source = gr.Radio([SOURCE_BUILTIN, SOURCE_UPLOAD], value=SOURCE_BUILTIN, label="Origen")
                    builtin = gr.Dropdown(list(dm.BUILTIN_DATASETS), value="Iris", label="Dataset incluido")
                    upload = gr.File(label="CSV o ZIP de imágenes", file_types=[".csv", ".zip"], visible=False)
                    load_btn = gr.Button("Cargar", variant="secondary")
                    target = gr.Dropdown(label="Variable a predecir", choices=[], visible=False)
                    task = gr.Radio(TASK_CHOICES, value="classification", label="Tarea")
                    exclude = gr.Dropdown(label="Columnas a excluir (IDs, fugas…)", multiselect=True, visible=False)
                    with gr.Accordion("Opciones de preprocesamiento", open=False):
                        seed = gr.Number(value=42, precision=0, label="Semilla de la partición")
                        scaling = gr.Radio(["standard", "minmax", "none"], value="standard", label="Escalado numérico")
                        max_onehot = gr.Slider(2, 50, value=10, step=1, label="Máx. categorías para one-hot (si no, ordinal)")
                        drop_dups = gr.Checkbox(value=True, label="Eliminar filas duplicadas antes de partir")
                        image_size = gr.Slider(8, 64, value=28, step=4, label="Tamaño de imagen (px)")
                    prep_btn = gr.Button("Preparar datos (80 / 10 / 10)", variant="primary")
                with gr.Column(scale=2):
                    data_info = gr.Markdown()
                    preview = gr.Dataframe(label="Vista previa (datos crudos)", visible=False, wrap=True)
                    gallery = gr.Gallery(label="Muestras", columns=6, height=260, visible=False)
                    prep_md = gr.Markdown()
                    dist = gr.Dataframe(label="Distribución por partición")
                    with gr.Accordion("Reporte completo de limpieza y preprocesamiento", open=False):
                        report = gr.JSON()

        with gr.Tab("2 · Entrenamiento"):
            with gr.Row():
                with gr.Column(scale=1):
                    lr = gr.Number(value=DEFAULT_HPARAMS["learning_rate"], label="Learning rate")
                    batch = gr.Dropdown([8, 16, 32, 64, 128, 256], value=DEFAULT_HPARAMS["batch_size"], label="Batch size")
                    epochs = gr.Slider(1, 300, value=DEFAULT_HPARAMS["epochs"], step=1, label="Épocas máximas")
                    optim = gr.Radio(["adam", "sgd"], value=DEFAULT_HPARAMS["optimizer"], label="Optimizador")
                    hidden = gr.Textbox(value="64, 32", label="Capas ocultas (neuronas por capa)")
                    dropout = gr.Slider(0.0, 0.7, value=DEFAULT_HPARAMS["dropout"], step=0.05, label="Dropout")
                    wd = gr.Number(value=DEFAULT_HPARAMS["weight_decay"], label="Weight decay (L2)")
                    patience = gr.Slider(1, 50, value=DEFAULT_HPARAMS["patience"], step=1, label="Paciencia de Early Stopping")
                    train_seed = gr.Number(value=42, precision=0, label="Semilla de entrenamiento")
                    with gr.Row():
                        train_btn = gr.Button("Entrenar", variant="primary")
                        stop_btn = gr.Button("Detener", variant="stop")
                with gr.Column(scale=2):
                    loss_plot = gr.LinePlot(
                        None, x="epoca", y="perdida", color="curva",
                        title="Pérdida: Train vs Validación", x_title="Época", y_title="Pérdida", height=360,
                    )
                    train_status = gr.Markdown("Prepara los datos y pulsa **Entrenar**.")

        with gr.Tab("3 · Evaluación en Test"):
            test_md = gr.Markdown("Las métricas aparecen al terminar el entrenamiento.")
            with gr.Row():
                test_table = gr.Dataframe(label="Métricas", scale=1)
                ckpt_file = gr.File(label="Mejor checkpoint (.pt)", scale=1)
            confusion = gr.Dataframe(label="Matriz de confusión (filas = real, columnas = predicho)", visible=False)
            per_class = gr.Dataframe(label="Métricas por clase", visible=False)
            scatter = gr.ScatterPlot(
                None, x="real", y="predicho",
                title="Predicho vs real (Test)", height=360, visible=False,
            )

        with gr.Tab("4 · Inferencia"):
            with gr.Row():
                with gr.Column(scale=1):
                    sample_idx = gr.Number(value=0, precision=0, label="Índice del ejemplo de Test")
                    with gr.Row():
                        show_btn = gr.Button("Predecir ejemplo")
                        rand_btn = gr.Button("Ejemplo aleatorio")
                    sample_img = gr.Image(label="Imagen", visible=False, height=220)
                    sample_row = gr.Dataframe(label="Features (crudas)", visible=False, wrap=True)
                with gr.Column(scale=1):
                    sample_md = gr.Markdown()
                    sample_label = gr.Label(label="Probabilidades", num_top_classes=5, visible=False)
            with gr.Accordion("Probar con una imagen propia (datasets de imágenes)", open=False):
                with gr.Row():
                    own_img = gr.Image(type="filepath", label="Imagen", height=220)
                    own_label = gr.Label(label="Predicción", num_top_classes=5)
                own_btn = gr.Button("Predecir imagen")

        with gr.Tab("Benchmarks"):
            gr.Markdown("### Corridas de esta sesión")
            runs_table = gr.Dataframe(pd.DataFrame(columns=RUN_COLUMNS), wrap=True)
            gr.Markdown("### Benchmarks de referencia (`scripts/benchmark.py`)")
            saved_bench = gr.Markdown(load_saved_benchmarks())

        # ----------------------------- eventos -----------------------------
        source.change(
            lambda s: (gr.update(visible=s == SOURCE_BUILTIN), gr.update(visible=s == SOURCE_UPLOAD)),
            source, [builtin, upload],
        )
        load_outputs = [raw_state, preview, gallery, target, task, exclude, data_info]
        hp_outputs = [lr, batch, epochs, optim, wd, hidden, dropout, patience]
        for trigger in (load_btn.click, builtin.change):
            trigger(load_source, [source, builtin, upload], load_outputs).then(
                apply_preset, [source, builtin], hp_outputs
            )
        target.input(suggest_task, [raw_state, target], [task, exclude])
        prep_btn.click(
            prepare_data,
            [raw_state, target, task, exclude, seed, image_size, max_onehot, scaling, drop_dups],
            [bundle_state, prep_md, report, dist],
        )
        train_btn.click(
            run_training,
            [bundle_state, lr, batch, epochs, optim, wd, hidden, dropout, patience, train_seed],
            [loss_plot, train_status, result_state, hp_state],
        ).then(
            evaluate,
            [bundle_state, result_state, hp_state, runs_state],
            [eval_state, test_md, test_table, confusion, per_class, scatter, ckpt_file, runs_state, runs_table],
        )
        stop_btn.click(stop_training, None, None)
        sample_outputs = [sample_img, sample_row, sample_md, sample_label]
        show_btn.click(show_sample, [bundle_state, eval_state, sample_idx], sample_outputs)
        rand_btn.click(random_index, bundle_state, sample_idx).then(
            show_sample, [bundle_state, eval_state, sample_idx], sample_outputs
        )
        own_btn.click(predict_upload, [bundle_state, result_state, own_img], own_label)
        demo.load(load_source, [source, builtin, upload], load_outputs).then(
            apply_preset, [source, builtin], hp_outputs
        )
        demo.load(lambda: load_saved_benchmarks(), None, saved_bench)
    return demo


if __name__ == "__main__":
    build_demo().queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[str(CHECKPOINT_DIR)],
    )
