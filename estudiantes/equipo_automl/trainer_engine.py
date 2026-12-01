"""Core Training Engine — Integrante 2 (PENDIENTE).

Este archivo fija el **contrato** que la UI (``app.py``) y los benchmarks
(``scripts/benchmark.py``) esperan. Las firmas, tipos y el formato del checkpoint no deben
cambiar sin avisar al equipo; el cuerpo de cada función es trabajo del Integrante 2.

Lo que recibe el motor (de ``data_manager.DataBundle``):
  * ``bundle.kind``: ``"tabular"`` (usar MLP) o ``"image"`` (usar CNN).
  * ``bundle.task``: ``"classification"`` → CrossEntropyLoss, ``y`` int64 ``(N,)``;
    ``"regression"`` → MSELoss, ``y`` float32 ``(N, 1)`` ya estandarizado.
  * ``bundle.input_shape`` y ``bundle.n_outputs`` para dimensionar la red.
  * ``bundle.dataloaders(batch_size)`` → ``{"train", "val", "test"}``. **Test no se usa aquí.**

Lo que debe implementar:
  1. ``build_model``: MLP (capas ocultas configurables + ReLU + Dropout) o CNN pequeña.
  2. ``train``: por época, feedforward → pérdida → ``loss.backward()`` → ``optimizer.step()``;
     evaluar pérdida de validación; Early Stopping con ``patience`` y ``min_delta``; guardar en
     ``config.checkpoint_path`` el mejor estado (menor ``val_loss``) y restaurarlo al final.
     Llamar ``on_epoch_end(EpochLog)`` después de cada época (la UI dibuja la curva en vivo) y
     detenerse si ``should_stop()`` devuelve ``True`` (botón "Detener").
  3. ``predict``: salidas del modelo en modo ``eval`` y sin gradientes (probabilidades softmax
     en clasificación; valores estandarizados en regresión).
  4. ``load_checkpoint``: reconstruir el modelo desde el ``.pt``.

Formato del checkpoint (``torch.save`` de un dict)::

    {"model_state": ..., "model_config": {...kwargs de build_model...},
     "train_config": asdict(config), "preprocessor": bundle.preprocessor.state_dict(),
     "best_epoch": int, "best_val_loss": float}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from data_manager import DataBundle

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


@dataclass
class TrainConfig:
    """Hiperparámetros que la UI expone al usuario."""

    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 50
    optimizer: Literal["adam", "sgd"] = "adam"
    momentum: float = 0.9  # solo SGD
    weight_decay: float = 0.0  # regularización L2
    hidden_layers: tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    patience: int = 8  # épocas sin mejorar val_loss antes de parar
    min_delta: float = 1e-4  # mejora mínima que cuenta como mejora
    seed: int = 42
    device: str = "cpu"
    checkpoint_path: Path = field(default_factory=lambda: CHECKPOINT_DIR / "best_model.pt")


@dataclass
class EpochLog:
    """Lo que se reporta a la UI al terminar cada época."""

    epoch: int  # empieza en 1
    train_loss: float
    val_loss: float
    val_metric: float  # accuracy (clasificación) o RMSE estandarizado (regresión)
    is_best: bool
    seconds: float


@dataclass
class TrainResult:
    model: "object"  # torch.nn.Module con los pesos del MEJOR epoch ya cargados
    history: list[EpochLog]
    best_epoch: int
    best_val_loss: float
    stopped_early: bool
    checkpoint_path: Path


def build_model(
    kind: Literal["tabular", "image"],
    input_shape: tuple[int, ...],
    n_outputs: int,
    hidden_layers: tuple[int, ...] = (64, 32),
    dropout: float = 0.1,
):
    """Devuelve un ``torch.nn.Module``: MLP si ``kind == "tabular"``, CNN si ``"image"``."""
    raise NotImplementedError("Integrante 2: definir la arquitectura MLP/CNN en PyTorch")


def train(
    bundle: DataBundle,
    config: TrainConfig,
    on_epoch_end: Callable[[EpochLog], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainResult:
    """Entrena con Train, valida con Val, aplica Early Stopping y guarda el mejor checkpoint."""
    raise NotImplementedError("Integrante 2: bucle feedforward + loss + backprop + early stopping")


def predict(model, X: np.ndarray, task: Literal["classification", "regression"], batch_size: int = 256) -> np.ndarray:
    """Clasificación → probabilidades ``(N, n_clases)``; regresión → ``(N, 1)`` estandarizado."""
    raise NotImplementedError("Integrante 2: inferencia en modo eval sin gradientes")


def load_checkpoint(path: str | Path):
    """Devuelve ``(modelo, checkpoint_dict)`` a partir de un ``.pt`` guardado por :func:`train`."""
    raise NotImplementedError("Integrante 2: reconstruir el modelo desde el checkpoint")
