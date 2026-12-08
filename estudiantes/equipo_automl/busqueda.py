"""Búsqueda automática de hiperparámetros (la parte "AutoML" del harness).

Búsqueda aleatoria: cada intento sortea una combinación del espacio ``SEARCH_SPACE``, entrena
con el motor (Train + Early Stopping con Val) y se califica con la **mejor pérdida de
Validation**. Gana el intento con menor ``val_loss``.

Regla anti data leakage: **Test no participa en la búsqueda**. Elegir hiperparámetros mirando
Test sería ajustarlos a Test; por eso la app y ``scripts/busqueda_hparams.py`` evalúan Test una
sola vez, con el ganador, después de terminar.

¿Por qué aleatoria y no en rejilla? Con el mismo número de intentos, la aleatoria prueba más
valores distintos de cada hiperparámetro importante (Bergstra & Bengio, 2012).
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

import metrics
from presets import DEFAULT_HPARAMS

# Cada entrada: ("log", mín, máx) → uniforme en escala logarítmica; ("choice", [opciones]).
SEARCH_SPACE: dict[str, tuple] = {
    "learning_rate": ("log", 1e-4, 3e-2),
    "batch_size": ("choice", [16, 32, 64, 128]),
    "hidden_layers": ("choice", [(32,), (64,), (128,), (64, 32), (128, 64), (256, 128)]),
    "dropout": ("choice", [0.0, 0.1, 0.2, 0.3]),
    "weight_decay": ("choice", [0.0, 1e-5, 1e-4, 1e-3]),
    "batch_norm": ("choice", [False, True]),
    "lr_scheduler": ("choice", ["none", "plateau"]),
}

SCORING_LABELS: dict[str, str] = {
    "val_loss": "menor val_loss",
    "val_f1_macro": "mayor F1 macro (Val)",
    "val_recall_macro": "mayor recall macro (Val)",
    "val_precision_macro": "mayor precisión macro (Val)",
}

TRIAL_COLUMNS = [
    "intento", "ronda", "lr", "batch", "capas", "dropout", "L2", "batchnorm", "scheduler", "pesos",
    "épocas", "mejor época", "val loss", "val métrica", "segundos",
]


@dataclass
class Trial:
    """Resumen de un intento evaluado durante la búsqueda de hiperparámetros."""

    number: int
    hparams: dict[str, Any]
    best_val_loss: float
    val_metric: float  # accuracy (clasificación) o RMSE estandarizado (regresión) en la mejor época
    epochs_run: int
    best_epoch: int
    seconds: float
    score: float = float("nan")
    scoring: str = "val_loss"
    round: int = 1
    task: str = ""

    def row(self) -> dict[str, Any]:
        """Convierte el intento en una fila tabular formateada para la UI."""
        hp = self.hparams
        shown_metric = self.score if self.scoring != "val_loss" and not math.isnan(self.score) else self.val_metric
        is_acc_metric = self.scoring == "val_loss" and self.task == "classification" and not math.isnan(shown_metric)
        metric_cell: Any = f"{shown_metric * 100:.1f}%" if is_acc_metric else round(shown_metric, 4)
        return {
            "intento": self.number,
            "ronda": self.round,
            "lr": float(f"{hp['learning_rate']:.2e}"),
            "batch": hp["batch_size"],
            "capas": "-".join(map(str, hp["hidden_layers"])) or "lineal",
            "dropout": hp["dropout"],
            "L2": hp["weight_decay"],
            "batchnorm": "sí" if hp.get("batch_norm") else "no",
            "scheduler": hp.get("lr_scheduler", "none"),
            "pesos": "sí" if hp.get("class_weights") else "no",
            "épocas": self.epochs_run,
            "mejor época": self.best_epoch,
            "val loss": round(self.best_val_loss, 4),
            "val métrica": metric_cell,
            "segundos": round(self.seconds, 1),
        }


@dataclass
class SearchResult:
    """Resultado completo de Auto-Train con el historial de intentos y el modelo ganador."""

    trials: list[Trial]
    best: Trial | None
    best_result: Any  # TrainResult del ganador (modelo con sus mejores pesos cargados)
    checkpoint_path: Path | None
    stopped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def sample_hparams(rng: np.random.Generator, space: dict[str, tuple] = SEARCH_SPACE) -> dict[str, Any]:
    """Sortea una combinación del espacio de búsqueda."""
    out: dict[str, Any] = {}
    for name, spec in space.items():
        if spec[0] == "log":
            low, high = math.log10(spec[1]), math.log10(spec[2])
            out[name] = float(10 ** rng.uniform(low, high))
        elif spec[0] == "choice":
            options = spec[1]
            out[name] = options[int(rng.integers(len(options)))]
        else:
            raise ValueError(f"tipo de rango desconocido para {name}: {spec[0]}")
    if out.get("optimizer") == "sgd" and out.get("learning_rate", 1.0) < 3e-3:
        out["learning_rate"] = float(min(0.1, out["learning_rate"] * 5.0))
    return out


def recommended_batch_size(bundle: Any) -> int:
    """Batch fijo adaptado al tamaño y tipo de dataset (evita desperdicio de CPU sin perder señal)."""
    n_train = max(2, int(len(bundle.y_train)))
    if getattr(bundle, "kind", "tabular") == "image":
        chosen = 64
    elif n_train < 500:
        chosen = 16
    elif n_train < 2500:
        chosen = 32
    elif n_train < 10000:
        chosen = 64
    else:
        chosen = 128
    return max(2, min(chosen, n_train))


def build_search_space(
    bundle: Any,
    *,
    class_weights_mode: str = "off",
    include_optimizer: bool = False,
    include_grad_clip: bool = True,
    tune_batch_size: bool = False,
) -> dict[str, tuple]:
    """Espacio de búsqueda adaptado al tamaño y tipo del dataset (solo mirando Train)."""
    n_train = int(len(bundle.y_train))
    kind = getattr(bundle, "kind", "tabular")
    task = getattr(bundle, "task", "classification")

    if kind == "image":
        layers: list[tuple[int, ...]] = [(32,), (64,), (128,), (128, 64)]
    elif n_train < 500:
        layers = [(), (16,), (32,), (64,), (64, 32)]
    elif n_train < 5000:
        layers = [(32,), (64,), (128,), (64, 32), (128, 64)]
    else:
        layers = [(64,), (128,), (64, 32), (128, 64), (256, 128)]

    space: dict[str, tuple] = {
        "learning_rate": ("log", 3e-4, 3e-2),
        "hidden_layers": ("choice", layers),
        "dropout": ("choice", [0.0, 0.1, 0.2, 0.3]),
        "weight_decay": ("choice", [0.0, 1e-5, 1e-4, 1e-3]),
        "batch_norm": ("choice", [False, True]),
        "lr_scheduler": ("choice", ["none", "plateau"]),
    }
    if tune_batch_size:
        if n_train < 500:
            batches = [b for b in (8, 16, 32) if b <= max(16, n_train // 4)] or [min(16, max(2, n_train))]
        elif n_train < 5000:
            batches = [16, 32, 64, 128]
        else:
            batches = [32, 64, 128, 256]
        space["batch_size"] = ("choice", batches)
    if class_weights_mode == "search" and task == "classification":
        space["class_weights"] = ("choice", [False, True])
    if include_optimizer:
        space["optimizer"] = ("choice", ["adam", "sgd"])
    if include_grad_clip:
        space["grad_clip"] = ("choice", [0.0, 1.0])
    return space


def _baseline_hparams(base_hparams: dict[str, Any], space: dict[str, tuple]) -> dict[str, Any]:
    hp = dict(base_hparams)
    batch_spec = space.get("batch_size")
    if batch_spec and batch_spec[0] == "choice" and batch_spec[1]:
        choices = batch_spec[1]
        if hp.get("batch_size") not in choices:
            target = int(hp.get("batch_size", 32))
            hp["batch_size"] = min(choices, key=lambda b: abs(b - target))
    return hp


def _priority_key(prioridad: dict[str, Any] | str | None) -> str | None:
    if isinstance(prioridad, dict):
        val = prioridad.get("prioridad")
        return str(val) if val else None
    return str(prioridad) if prioridad else None


def _train_imbalance_ratio(bundle: Any) -> float:
    if getattr(bundle, "task", None) != "classification":
        return 1.0
    counts = np.bincount(np.asarray(bundle.y_train, dtype=int))
    pos = counts[counts > 0]
    if len(pos) < 2:
        return 1.0
    return float(pos.max() / pos.min())


def recommend_search_strategy(
    bundle: Any,
    prioridad: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Elige métrica de Validation, manejo de pesos y presupuesto solo mirando Train y la prioridad."""
    prio = _priority_key(prioridad)
    task = getattr(bundle, "task", "classification")
    kind = getattr(bundle, "kind", "tabular")
    n_train = int(len(bundle.y_train))
    imbalance = _train_imbalance_ratio(bundle)

    if task == "regression":
        scoring = "val_loss"
        class_weights_mode = "off"
    else:
        if prio == "no_perder_casos":
            scoring = "val_recall_macro"
            class_weights_mode = "on"
        elif prio == "no_falsas_alarmas":
            scoring = "val_precision_macro"
            class_weights_mode = "search"
        elif imbalance >= 3.0:
            scoring = "val_f1_macro"
            class_weights_mode = "search"
        elif prio == "equilibrio":
            # Si explora class_weights sí/no, CrossEntropyLoss cambia de escala → usar F1 macro en Val.
            scoring = "val_f1_macro"
            class_weights_mode = "search"
        else:
            scoring = "val_loss"
            class_weights_mode = "off"

    augment = kind == "image"
    batch_size = recommended_batch_size(bundle)
    n_trials = 6 if kind == "image" else (8 if n_train > 5000 else 10)
    search_epochs = 15 if kind == "image" else 25
    final_epochs = 35 if kind == "image" else 60

    reasons: list[str] = [f"criterio `{SCORING_LABELS[scoring]}`", f"batch fijo {batch_size}"]
    if prio:
        reasons.append(f"prioridad `{prio}`")
    if task == "classification" and imbalance >= 3.0:
        reasons.append(f"desbalance en Train ({imbalance:.1f}:1)")
    if class_weights_mode == "on":
        reasons.append("pesos por clase activados")
    elif class_weights_mode == "search":
        reasons.append("explora pesos por clase (sí/no)")
    if augment:
        reasons.append("augmentation en imágenes de Train")
    reasons.append(f"reentrenamiento final ({final_epochs} épocas)")

    return {
        "scoring": scoring,
        "class_weights_mode": class_weights_mode,
        "batch_size": batch_size,
        "augment": augment,
        "n_trials": n_trials,
        "search_epochs": search_epochs,
        "final_epochs": final_epochs,
        "imbalance_ratio": round(imbalance, 2),
        "prioridad": prio,
        "explanation": " · ".join(reasons),
    }


def _evaluate_val_score(bundle: Any, engine: Any, result: Any, scoring: str) -> float:
    if scoring == "val_loss" or getattr(bundle, "task", None) != "classification":
        return float(result.best_val_loss)
    val_proba = engine.predict(result.model, bundle.X_val, "classification")
    res = metrics.classification_metrics(bundle.y_val, val_proba, bundle.class_names)
    key = {
        "val_f1_macro": "f1_macro",
        "val_recall_macro": "recall_macro",
        "val_precision_macro": "precision_macro",
    }[scoring]
    return float(res[key])


def random_search(
    bundle: Any,
    engine: Any,
    base_hparams: dict[str, Any],
    n_trials: int = 10,
    seed: int = 0,
    space: dict[str, tuple] = SEARCH_SPACE,
    checkpoint_path: Path | None = None,
    on_trial_end: Callable[[Trial, Trial], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    scoring: str = "val_loss",
    retrain_epochs: int = 0,
    on_status: Callable[[str], None] | None = None,
    include_baseline: bool = False,
) -> SearchResult:
    """Corre ``n_trials`` entrenamientos con hiperparámetros sorteados y devuelve el mejor.

    ``base_hparams`` da los valores que no se buscan (épocas, paciencia, semilla, optimizador…).
    ``on_trial_end(trial, best_so_far)`` sirve para mostrar el avance en vivo.
    Test **no** se toca aquí.
    """
    if n_trials < 1:
        raise ValueError("n_trials debe ser >= 1")
    if scoring not in SCORING_LABELS:
        raise ValueError(f"scoring desconocido: {scoring}")
    effective_scoring = scoring if getattr(bundle, "task", None) == "classification" else "val_loss"

    rng = np.random.default_rng(seed)
    workdir = Path(tempfile.mkdtemp(prefix="automl_busqueda_"))
    trials: list[Trial] = []
    best: Trial | None = None
    best_result = None
    best_ckpt: Path | None = None
    stopped = False
    retrained = False
    retrain_meta: dict[str, Any] = {}
    t_total = time.perf_counter()
    try:
        for number in range(1, n_trials + 1):
            if should_stop is not None and should_stop():
                stopped = True
                break
            if include_baseline and number == 1:
                hp = _baseline_hparams(base_hparams, space)
            else:
                hp = {**base_hparams, **sample_hparams(rng, space)}
            hp.pop("checkpoint_path", None)
            ckpt = workdir / f"intento_{number}.pt"
            config = engine.TrainConfig(**hp, checkpoint_path=ckpt)
            t0 = time.time()
            result = engine.train(bundle, config, should_stop=should_stop)
            best_log = min(result.history, key=lambda h: h.val_loss) if result.history else None
            score = _evaluate_val_score(bundle, engine, result, effective_scoring)
            trial = Trial(
                number=number,
                hparams=hp,
                best_val_loss=float(result.best_val_loss),
                val_metric=float(best_log.val_metric) if best_log else float("nan"),
                epochs_run=len(result.history),
                best_epoch=int(result.best_epoch),
                seconds=time.time() - t0,
                score=score,
                scoring=effective_scoring,
                round=1,
                task=bundle.task,
            )
            trials.append(trial)
            if best is None or _better(trial, best, effective_scoring):
                best, best_result, best_ckpt = trial, result, ckpt
            if on_trial_end is not None:
                on_trial_end(trial, best)

        retrain_ep_used = 0
        if (
            not stopped
            and best is not None
            and int(retrain_epochs) > int(base_hparams.get("epochs", 0))
            and (should_stop is None or not should_stop())
        ):
            if on_status is not None:
                on_status(
                    f"⏳ Reentrenando ganador (intento **{best.number}**) hasta **{int(retrain_epochs)}** épocas…"
                )
            retrain_ckpt = workdir / "winner_retrain.pt"
            retrain_hp = {
                **best.hparams,
                "epochs": int(retrain_epochs),
                "patience": max(int(base_hparams.get("patience", 8)), int(retrain_epochs) // 5),
            }
            retrain_hp.pop("checkpoint_path", None)
            retrain_cfg = engine.TrainConfig(**retrain_hp, checkpoint_path=retrain_ckpt)
            retrain_res = engine.train(bundle, retrain_cfg, should_stop=should_stop)
            retrain_ep_used = len(retrain_res.history)
            if retrain_res.history:
                best_result = retrain_res
                best_ckpt = retrain_ckpt
                best.hparams = retrain_hp
                retrained = True
                retrain_meta = {
                    "retrain_epochs": int(retrain_epochs),
                    "retrain_best_epoch": int(retrain_res.best_epoch),
                    "retrain_best_val_loss": float(retrain_res.best_val_loss),
                }
            if should_stop is not None and should_stop():
                stopped = True

        final_ckpt = None
        if best_ckpt is not None and best_ckpt.exists():
            final_ckpt = Path(checkpoint_path) if checkpoint_path else best_ckpt
            if final_ckpt != best_ckpt:
                final_ckpt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_ckpt, final_ckpt)
                best_result.checkpoint_path = final_ckpt
    finally:
        if checkpoint_path is not None:
            shutil.rmtree(workdir, ignore_errors=True)
    search_epochs_used = sum(t.epochs_run for t in trials)
    return SearchResult(
        trials=trials,
        best=best,
        best_result=best_result,
        checkpoint_path=final_ckpt,
        stopped=stopped,
        meta={
            "method": "random",
            "n_trials": n_trials,
            "seed": seed,
            "scoring": effective_scoring,
            "criterio": SCORING_LABELS[effective_scoring],
            "retrained": retrained,
            "total_epochs": search_epochs_used + retrain_ep_used,
            "total_seconds": round(time.perf_counter() - t_total, 2),
            **retrain_meta,
        },
    )


def successive_halving(
    bundle: Any,
    engine: Any,
    base_hparams: dict[str, Any],
    n_candidates: int = 12,
    min_epochs: int = 5,
    max_epochs: int = 25,
    halving_factor: int = 2,
    seed: int = 0,
    space: dict[str, tuple] | None = None,
    checkpoint_path: Path | None = None,
    on_trial_end: Callable[[Trial, Trial], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    scoring: str = "val_loss",
    retrain_epochs: int = 0,
    on_status: Callable[[str], None] | None = None,
    include_baseline: bool = True,
) -> SearchResult:
    """Búsqueda multi-ronda (Successive Halving): descarta rápido los malos y refina los mejores."""
    if n_candidates < 1:
        raise ValueError("n_candidates debe ser >= 1")
    if min_epochs < 1 or max_epochs < 1:
        raise ValueError("min_epochs y max_epochs deben ser >= 1")
    if halving_factor < 2:
        raise ValueError("halving_factor debe ser >= 2")
    if scoring not in SCORING_LABELS:
        raise ValueError(f"scoring desconocido: {scoring}")
    effective_scoring = scoring if getattr(bundle, "task", None) == "classification" else "val_loss"

    active_space = space if space is not None else build_search_space(bundle)
    rng = np.random.default_rng(seed)
    candidates: list[dict[str, Any]] = []
    for idx in range(n_candidates):
        if include_baseline and idx == 0:
            hp = _baseline_hparams(base_hparams, active_space)
        else:
            hp = {**base_hparams, **sample_hparams(rng, active_space)}
        hp.pop("checkpoint_path", None)
        candidates.append(hp)

    workdir = Path(tempfile.mkdtemp(prefix="automl_halving_"))
    all_trials: list[Trial] = []
    best: Trial | None = None
    best_result = None
    best_ckpt: Path | None = None
    stopped = False
    retrained = False
    retrain_meta: dict[str, Any] = {}
    t_total = time.perf_counter()

    round_num = 0
    round_epochs = min(int(min_epochs), int(max_epochs))
    pool = candidates
    last_round_entries: list[tuple[Trial, Any, Path, dict[str, Any]]] = []

    try:
        while pool:
            round_num += 1
            if on_status is not None:
                on_status(
                    f"⏳ **Ronda {round_num}**: evaluando **{len(pool)}** candidatos × **{round_epochs}** épocas…"
                )
            current_entries: list[tuple[Trial, Any, Path, dict[str, Any]]] = []
            for hp_cand in pool:
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                number = len(all_trials) + 1
                hp_run = {
                    **hp_cand,
                    "epochs": round_epochs,
                    "patience": max(3, min(int(base_hparams.get("patience", 8)), round_epochs)),
                }
                ckpt = workdir / f"ronda_{round_num}_intento_{number}.pt"
                config = engine.TrainConfig(**hp_run, checkpoint_path=ckpt)
                t0 = time.time()
                result = engine.train(bundle, config, should_stop=should_stop)
                best_log = min(result.history, key=lambda h: h.val_loss) if result.history else None
                score = _evaluate_val_score(bundle, engine, result, effective_scoring)
                trial = Trial(
                    number=number,
                    hparams=hp_run,
                    best_val_loss=float(result.best_val_loss),
                    val_metric=float(best_log.val_metric) if best_log else float("nan"),
                    epochs_run=len(result.history),
                    best_epoch=int(result.best_epoch),
                    seconds=time.time() - t0,
                    score=score,
                    scoring=effective_scoring,
                    round=round_num,
                    task=bundle.task,
                )
                all_trials.append(trial)
                current_entries.append((trial, result, ckpt, hp_cand))
                if best is None or _better(trial, best, effective_scoring):
                    best, best_result, best_ckpt = trial, result, ckpt
                if on_trial_end is not None:
                    on_trial_end(trial, best)

            if current_entries:
                last_round_entries = current_entries
            if stopped or len(pool) <= 1 or round_epochs >= int(max_epochs):
                break

            ranked = sorted(
                current_entries,
                key=lambda item: _trial_sort_key(item[0], effective_scoring),
            )
            keep = min(len(pool) - 1, max(1, len(pool) // halving_factor))
            pool = [item[3] for item in ranked[:keep]]
            next_epochs = max(round_epochs + 1, int(round(round_epochs * halving_factor)))
            round_epochs = min(int(max_epochs), next_epochs)

        if last_round_entries:
            winner_entry = min(
                last_round_entries,
                key=lambda item: _trial_sort_key(item[0], effective_scoring),
            )
            best, best_result, best_ckpt, winner_hp = winner_entry
        else:
            winner_hp = best.hparams if best is not None else {}

        retrain_ep_used = 0
        if (
            not stopped
            and best is not None
            and int(retrain_epochs) > int(max_epochs)
            and (should_stop is None or not should_stop())
        ):
            if on_status is not None:
                on_status(
                    f"⏳ Reentrenando ganador (intento **{best.number}**) hasta **{int(retrain_epochs)}** épocas…"
                )
            retrain_ckpt = workdir / "winner_retrain.pt"
            retrain_hp = {
                **winner_hp,
                "epochs": int(retrain_epochs),
                "patience": max(int(base_hparams.get("patience", 8)), int(retrain_epochs) // 5),
            }
            retrain_hp.pop("checkpoint_path", None)
            retrain_cfg = engine.TrainConfig(**retrain_hp, checkpoint_path=retrain_ckpt)
            retrain_res = engine.train(bundle, retrain_cfg, should_stop=should_stop)
            retrain_ep_used = len(retrain_res.history)
            if retrain_res.history:
                best_result = retrain_res
                best_ckpt = retrain_ckpt
                best.hparams = retrain_hp
                retrained = True
                retrain_meta = {
                    "retrain_epochs": int(retrain_epochs),
                    "retrain_best_epoch": int(retrain_res.best_epoch),
                    "retrain_best_val_loss": float(retrain_res.best_val_loss),
                }
            if should_stop is not None and should_stop():
                stopped = True

        final_ckpt = None
        if best_ckpt is not None and best_ckpt.exists():
            final_ckpt = Path(checkpoint_path) if checkpoint_path else best_ckpt
            if final_ckpt != best_ckpt:
                final_ckpt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_ckpt, final_ckpt)
                best_result.checkpoint_path = final_ckpt
    finally:
        if checkpoint_path is not None:
            shutil.rmtree(workdir, ignore_errors=True)

    search_epochs_used = sum(t.epochs_run for t in all_trials)
    return SearchResult(
        trials=all_trials,
        best=best,
        best_result=best_result,
        checkpoint_path=final_ckpt,
        stopped=stopped,
        meta={
            "method": "successive_halving",
            "rounds": round_num,
            "n_candidates": len(candidates),
            "n_trials": len(all_trials),
            "seed": seed,
            "scoring": effective_scoring,
            "criterio": SCORING_LABELS[effective_scoring],
            "retrained": retrained,
            "total_epochs": search_epochs_used + retrain_ep_used,
            "epochs_saved": max(0, len(candidates) * int(max_epochs) - search_epochs_used),
            "total_seconds": round(time.perf_counter() - t_total, 2),
            **retrain_meta,
        },
    )


def auto_train(
    bundle: Any,
    engine: Any,
    *,
    prioridad: dict[str, Any] | str | None = None,
    n_trials: int | None = None,
    search_epochs: int | None = None,
    final_epochs: int | None = None,
    patience: int = 8,
    seed: int = 0,
    train_seed: int = 42,
    checkpoint_path: Path | None = None,
    on_trial_end: Callable[[Trial, Trial], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    method: str = "halving",
    include_optimizer: bool = False,
    include_grad_clip: bool = True,
    tune_batch_size: bool = False,
    include_baseline: bool = True,
) -> SearchResult:
    """Auto-Train unificado: adapta espacio y estrategia al dataset y reentrena al ganador."""
    strategy = recommend_search_strategy(bundle, prioridad)
    space = build_search_space(
        bundle,
        class_weights_mode=strategy["class_weights_mode"],
        include_optimizer=include_optimizer,
        include_grad_clip=include_grad_clip,
        tune_batch_size=tune_batch_size,
    )
    use_trials = int(n_trials) if n_trials is not None else int(strategy["n_trials"])
    use_epochs = int(search_epochs) if search_epochs is not None else int(strategy["search_epochs"])
    use_final = int(strategy["final_epochs"]) if final_epochs is None else int(final_epochs)
    base_hparams = {
        **DEFAULT_HPARAMS,
        "batch_size": int(strategy["batch_size"]),
        "epochs": use_epochs,
        "patience": int(patience),
        "seed": int(train_seed),
        "class_weights": strategy["class_weights_mode"] == "on",
        "augment": bool(strategy["augment"]),
    }
    if method == "halving":
        res = successive_halving(
            bundle,
            engine,
            base_hparams,
            n_candidates=use_trials,
            min_epochs=max(4, use_epochs // 4),
            max_epochs=use_epochs,
            halving_factor=3 if use_trials >= 9 else 2,
            seed=int(seed),
            space=space,
            checkpoint_path=checkpoint_path,
            on_trial_end=on_trial_end,
            should_stop=should_stop,
            scoring=strategy["scoring"],
            retrain_epochs=use_final,
            on_status=on_status,
            include_baseline=include_baseline,
        )
    elif method == "random":
        res = random_search(
            bundle,
            engine,
            base_hparams,
            n_trials=use_trials,
            seed=int(seed),
            space=space,
            checkpoint_path=checkpoint_path,
            on_trial_end=on_trial_end,
            should_stop=should_stop,
            scoring=strategy["scoring"],
            retrain_epochs=use_final,
            on_status=on_status,
            include_baseline=include_baseline,
        )
    else:
        raise ValueError(f"method desconocido: {method} (usa 'halving' o 'random')")
    res.meta["estrategia"] = strategy
    return res


def _trial_sort_key(trial: Trial, scoring: str = "val_loss") -> tuple:
    if scoring == "val_loss":
        return (math.isnan(trial.best_val_loss), trial.best_val_loss)
    return (
        math.isnan(trial.score),
        -trial.score if not math.isnan(trial.score) else 0.0,
        math.isnan(trial.best_val_loss),
        trial.best_val_loss,
    )


def _better(a: Trial, b: Trial, scoring: str = "val_loss") -> bool:
    """Compara dos intentos según el criterio activo (NaN nunca gana)."""
    if scoring == "val_loss":
        if math.isnan(a.best_val_loss):
            return False
        return math.isnan(b.best_val_loss) or a.best_val_loss < b.best_val_loss
    if math.isnan(a.score):
        return False
    if math.isnan(b.score):
        return True
    if a.score != b.score:
        return a.score > b.score
    if math.isnan(a.best_val_loss):
        return False
    return math.isnan(b.best_val_loss) or a.best_val_loss < b.best_val_loss


def trials_table(trials: list[Trial]):
    """Intentos ordenados del mejor al peor, listos para mostrar."""
    import pandas as pd

    scoring = trials[0].scoring if trials else "val_loss"
    ordered = sorted(trials, key=lambda t: _trial_sort_key(t, scoring))
    rows = [t.row() for t in ordered]
    return pd.DataFrame(rows, columns=TRIAL_COLUMNS)


def _avg_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _spearman_abs(xs: list[float], ys: list[float]) -> float:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx**2).sum() * (ry**2).sum()))
    return abs(float((rx * ry).sum() / denom)) if denom > 1e-12 else 0.0


def _compute_sensitivity_rows(records: list[tuple[dict[str, Any], float]]) -> list[dict[str, Any]]:
    """Calcula impacto (|Spearman| para numéricos, eta² para categóricos) sobre ``records``."""
    if len(records) < 3:
        return []
    ys = [v for _, v in records]
    y_arr = np.asarray(ys, dtype=float)
    y_mean = float(y_arr.mean())
    ss_total = float(((y_arr - y_mean) ** 2).sum())

    numeric_params = ("learning_rate", "dropout", "weight_decay", "grad_clip")
    cat_params = ("hidden_layers", "batch_size", "batch_norm", "lr_scheduler", "class_weights", "optimizer")
    report: list[dict[str, Any]] = []

    for param in numeric_params:
        vals = [float(hp.get(param, 0.0)) for hp, _ in records]
        if len(set(vals)) < 2:
            continue
        best_idx = int(np.argmax(y_arr))
        report.append(
            {
                "param": param,
                "kind": "numeric",
                "impact": round(_spearman_abs(vals, ys), 4),
                "best_value": vals[best_idx],
                "n_unique": len(set(vals)),
            }
        )

    for param in cat_params:
        groups: dict[str, list[float]] = {}
        for hp, y_val in records:
            raw = hp.get(param)
            if param == "hidden_layers":
                key = "-".join(map(str, raw)) if isinstance(raw, (list, tuple)) else (str(raw) if raw else "lineal")
            else:
                key = str(raw)
            groups.setdefault(key, []).append(y_val)
        if len(groups) < 2:
            continue
        if ss_total <= 1e-12:
            eta_sq = 0.0
        else:
            ss_between = sum(len(g) * (float(np.mean(g)) - y_mean) ** 2 for g in groups.values())
            eta_sq = float(ss_between / ss_total)
        best_group = max(groups.items(), key=lambda kv: float(np.mean(kv[1])))[0]
        report.append(
            {
                "param": param,
                "kind": "categorical",
                "impact": round(eta_sq, 4),
                "best_value": best_group,
                "n_unique": len(groups),
            }
        )

    report.sort(key=lambda r: r["impact"], reverse=True)
    return report


def analyze_trials(trials: list[Trial]) -> list[dict[str, Any]]:
    """Mide cuánto influyó cada hiperparámetro en Validation (|Spearman| o eta²)."""
    if len(trials) < 3:
        return []
    scoring = trials[0].scoring
    valid: list[tuple[dict[str, Any], float]] = []
    for t in trials:
        val = -t.best_val_loss if scoring == "val_loss" else t.score
        if not math.isnan(val):
            valid.append((t.hparams, float(val)))
    return _compute_sensitivity_rows(valid)


SENSITIVITY_COLUMNS = ["hiperparámetro", "impacto (0–1)", "mejor valor observado"]


def sensitivity_from_table(df: Any) -> Any:
    """Calcula sensibilidad de hiperparámetros a partir del DataFrame de ``trials_table`` para la UI."""
    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or len(df) < 3:
        return pd.DataFrame(columns=SENSITIVITY_COLUMNS)
    records: list[tuple[dict[str, Any], float]] = []
    for _, row in df.iterrows():
        try:
            loss = float(row.get("val loss", float("nan")))
        except (TypeError, ValueError):
            continue
        if math.isnan(loss):
            continue
        hp = {
            "learning_rate": row.get("lr", 0.0),
            "batch_size": row.get("batch", 0),
            "hidden_layers": row.get("capas", "lineal"),
            "dropout": row.get("dropout", 0.0),
            "weight_decay": row.get("L2", 0.0),
            "batch_norm": row.get("batchnorm", "no"),
            "lr_scheduler": row.get("scheduler", "none"),
            "class_weights": row.get("pesos", "no"),
        }
        records.append((hp, -loss))
    rows = [
        {
            "hiperparámetro": r["param"],
            "impacto (0–1)": r["impact"],
            "mejor valor observado": str(r["best_value"]),
        }
        for r in _compute_sensitivity_rows(records)
    ]
    return pd.DataFrame(rows, columns=SENSITIVITY_COLUMNS)
