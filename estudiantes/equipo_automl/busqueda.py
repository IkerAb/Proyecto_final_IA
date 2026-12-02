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

TRIAL_COLUMNS = [
    "intento", "lr", "batch", "capas", "dropout", "L2", "batchnorm", "scheduler",
    "épocas", "mejor época", "val loss", "val métrica", "segundos",
]


@dataclass
class Trial:
    number: int
    hparams: dict[str, Any]
    best_val_loss: float
    val_metric: float  # accuracy (clasificación) o RMSE estandarizado (regresión) en la mejor época
    epochs_run: int
    best_epoch: int
    seconds: float

    def row(self) -> dict[str, Any]:
        hp = self.hparams
        return {
            "intento": self.number,
            "lr": float(f"{hp['learning_rate']:.2e}"),
            "batch": hp["batch_size"],
            "capas": "-".join(map(str, hp["hidden_layers"])) or "lineal",
            "dropout": hp["dropout"],
            "L2": hp["weight_decay"],
            "batchnorm": "sí" if hp.get("batch_norm") else "no",
            "scheduler": hp.get("lr_scheduler", "none"),
            "épocas": self.epochs_run,
            "mejor época": self.best_epoch,
            "val loss": round(self.best_val_loss, 4),
            "val métrica": round(self.val_metric, 4),
            "segundos": round(self.seconds, 1),
        }


@dataclass
class SearchResult:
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
    return out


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
) -> SearchResult:
    """Corre ``n_trials`` entrenamientos con hiperparámetros sorteados y devuelve el mejor.

    ``base_hparams`` da los valores que no se buscan (épocas, paciencia, semilla, optimizador…).
    ``on_trial_end(trial, best_so_far)`` sirve para mostrar el avance en vivo.
    Test **no** se toca aquí.
    """
    if n_trials < 1:
        raise ValueError("n_trials debe ser >= 1")
    rng = np.random.default_rng(seed)
    workdir = Path(tempfile.mkdtemp(prefix="automl_busqueda_"))
    trials: list[Trial] = []
    best: Trial | None = None
    best_result = None
    best_ckpt: Path | None = None
    stopped = False
    try:
        for number in range(1, n_trials + 1):
            if should_stop is not None and should_stop():
                stopped = True
                break
            hp = {**base_hparams, **sample_hparams(rng, space)}
            ckpt = workdir / f"intento_{number}.pt"
            config = engine.TrainConfig(**hp, checkpoint_path=ckpt)
            t0 = time.time()
            result = engine.train(bundle, config, should_stop=should_stop)
            best_log = min(result.history, key=lambda h: h.val_loss) if result.history else None
            trial = Trial(
                number=number,
                hparams=hp,
                best_val_loss=float(result.best_val_loss),
                val_metric=float(best_log.val_metric) if best_log else float("nan"),
                epochs_run=len(result.history),
                best_epoch=int(result.best_epoch),
                seconds=time.time() - t0,
            )
            trials.append(trial)
            if best is None or _better(trial, best):
                best, best_result, best_ckpt = trial, result, ckpt
            if on_trial_end is not None:
                on_trial_end(trial, best)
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
    return SearchResult(
        trials=trials,
        best=best,
        best_result=best_result,
        checkpoint_path=final_ckpt,
        stopped=stopped,
        meta={"n_trials": n_trials, "seed": seed, "criterio": "menor val_loss"},
    )


def _better(a: Trial, b: Trial) -> bool:
    """Menor val_loss gana; un NaN nunca gana."""
    if math.isnan(a.best_val_loss):
        return False
    return math.isnan(b.best_val_loss) or a.best_val_loss < b.best_val_loss


def trials_table(trials: list[Trial]):
    """Intentos ordenados del mejor al peor, listos para mostrar."""
    import pandas as pd

    rows = [t.row() for t in sorted(trials, key=lambda t: (math.isnan(t.best_val_loss), t.best_val_loss))]
    return pd.DataFrame(rows, columns=TRIAL_COLUMNS)
