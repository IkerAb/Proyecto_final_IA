"""Hiperparámetros sugeridos por dataset y carga del motor de entrenamiento — Integrante 3.

La app y ``scripts/benchmark.py`` comparten estos valores para que los benchmarks del README
se puedan reproducir desde la interfaz.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType
from typing import Any

# Claves = argumentos de trainer_engine.TrainConfig
DEFAULT_HPARAMS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "batch_size": 32,
    "epochs": 100,
    "optimizer": "adam",
    "weight_decay": 1e-4,
    "hidden_layers": (64, 32),
    "dropout": 0.1,
    "patience": 10,
    "seed": 42,
}

PRESETS: dict[str, dict[str, Any]] = {
    "Iris": {**DEFAULT_HPARAMS, "learning_rate": 1e-2, "batch_size": 16, "hidden_layers": (16,), "patience": 15},
    "Wine Quality (tinto)": {**DEFAULT_HPARAMS, "batch_size": 64, "hidden_layers": (64, 32), "dropout": 0.2},
    # Comparación con 3 semillas: augmentation + BatchNorm + scheduler sube Test de 0.950 ± 0.004 a
    # 0.978 ± 0.002. En Iris y Wine esas mejoras no superan el ruido entre semillas, así que esos
    # presets quedan como estaban.
    "MNIST (2000 imágenes)": {
        **DEFAULT_HPARAMS, "batch_size": 64, "epochs": 40, "hidden_layers": (128,), "dropout": 0.25, "patience": 10,
        "augment": True, "batch_norm": True, "lr_scheduler": "plateau",
    },
}


def load_engine() -> ModuleType:
    """Importa el motor. ``AUTOML_ENGINE`` permite inyectar otro módulo con el mismo contrato
    (las pruebas usan ``tests.fake_engine`` mientras el Integrante 2 termina el suyo)."""
    return importlib.import_module(os.environ.get("AUTOML_ENGINE", "trainer_engine"))


def parse_hidden_layers(text: str) -> tuple[int, ...]:
    """``"128, 64"`` → ``(128, 64)``; vacío → sin capas ocultas."""
    parts = [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip()]
    layers = tuple(int(p) for p in parts)
    if any(n <= 0 or n > 4096 for n in layers):
        raise ValueError("Cada capa oculta debe tener entre 1 y 4096 neuronas")
    return layers
