"""Doble de prueba del motor (NO es la implementación del Integrante 2).

Cumple el contrato de ``trainer_engine.py`` con un modelo lineal mínimo para que la UI y los
benchmarks se puedan probar mientras el motor real está en desarrollo:

    AUTOML_ENGINE=tests.fake_engine python app.py
"""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from trainer_engine import EpochLog, TrainConfig, TrainResult  # noqa: F401  (se reexporta TrainConfig)


def build_model(kind, input_shape, n_outputs, hidden_layers=(), dropout=0.0):
    return nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(input_shape)), n_outputs))


def train(bundle, config, on_epoch_end=None, should_stop=None):
    torch.manual_seed(config.seed)
    model = build_model(bundle.kind, bundle.input_shape, bundle.n_outputs)
    loss_fn = nn.CrossEntropyLoss() if bundle.task == "classification" else nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    Xtr, ytr = (torch.from_numpy(a) for a in bundle.arrays("train"))
    Xva, yva = (torch.from_numpy(a) for a in bundle.arrays("val"))
    history, best = [], (float("inf"), 0, None)
    for epoch in range(1, min(config.epochs, 15) + 1):
        t0 = time.time()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()
        with torch.no_grad():
            out = model(Xva)
            val = float(loss_fn(out, yva))
            metric = float((out.argmax(1) == yva).float().mean()) if bundle.task == "classification" else val**0.5
        is_best = val < best[0]
        if is_best:
            best = (val, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        log = EpochLog(epoch, float(loss), val, metric, is_best, time.time() - t0)
        history.append(log)
        if on_epoch_end:
            on_epoch_end(log)
        if should_stop and should_stop():
            break
    model.load_state_dict(best[2])
    config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best[2], "train_config": {**asdict(config), "checkpoint_path": str(config.checkpoint_path)},
                "preprocessor": bundle.preprocessor.state_dict(), "best_epoch": best[1], "best_val_loss": best[0]},
               config.checkpoint_path)
    return TrainResult(model, history, best[1], best[0], len(history) < config.epochs, config.checkpoint_path)


def predict(model, X, task, batch_size=256):
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
    return (torch.softmax(out, 1) if task == "classification" else out).numpy()


def load_checkpoint(path):
    raise NotImplementedError
