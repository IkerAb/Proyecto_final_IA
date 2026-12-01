"""Core Training Engine — Integrante 2.

Este archivo es el contrato que la UI (``app.py``) y los benchmarks
(``scripts/benchmark.py``) esperan. Las firmas, los tipos y el formato del
checkpoint no cambian: el cuerpo entrena de verdad.

Lo que recibe el motor (de ``data_manager.DataBundle``):
  * ``bundle.kind``: ``"tabular"`` (MLP) o ``"image"`` (CNN).
  * ``bundle.task``: ``"classification"`` → CrossEntropyLoss, ``y`` int64 ``(N,)``;
    ``"regression"`` → MSELoss, ``y`` float32 ``(N, 1)`` ya estandarizado.
  * ``bundle.input_shape`` y ``bundle.n_outputs`` para dimensionar la red.
  * ``bundle.dataloaders(batch_size)`` → ``{"train", "val", "test"}``. **Test no se usa aquí.**

Un paso de entrenamiento, siempre en este orden:

1. ``optimizer.zero_grad()`` borra el gradiente del lote anterior. PyTorch lo
   acumula: sin este borrado, el lote nuevo se suma al anterior.
2. ``model(x)`` es el pase hacia adelante. La última capa no tiene activación:
   entrega logits o el número crudo de la regresión.
3. ``criterion(pred, y)`` es la pérdida del lote.
4. ``loss.backward()`` escribe ``.grad`` en cada peso. Todavía no los mueve.
5. ``optimizer.step()`` mueve los pesos con Adam o SGD.

La validación repite 2 y 3 en ``model.eval()``, para que Dropout no prenda.
Early stopping mira ``val_loss`` y, al terminar, deja cargados los pesos de la
mejor época.

Mejoras opcionales (apagadas por defecto, así que el comportamiento base no cambia):

* ``batch_norm``: BatchNorm después de cada capa lineal/convolucional; estabiliza y acelera.
* ``lr_scheduler="plateau"``: divide el learning rate entre 2 cuando ``val_loss`` se estanca.
* ``grad_clip``: recorta la norma del gradiente antes de ``optimizer.step()``.
* ``class_weights``: pesa la pérdida por clase (inverso de la frecuencia en **Train**).
* ``augment``: desplazamientos y rotaciones pequeñas de las imágenes de Train en cada época.

Formato del checkpoint (``torch.save`` de un dict)::

    {"model_state": ..., "model_config": {...kwargs de build_model...},
     "train_config": asdict(config), "preprocessor": bundle.preprocessor.state_dict(),
     "best_epoch": int, "best_val_loss": float}
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from torch import Tensor, nn

from data_manager import DataBundle

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"

Kind = Literal["tabular", "image"]
TaskName = Literal["classification", "regression"]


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
    # Mejoras opcionales; los valores por defecto reproducen el motor original.
    batch_norm: bool = False
    lr_scheduler: Literal["none", "plateau"] = "none"
    scheduler_patience: int = 3  # épocas estancadas antes de bajar el learning rate
    scheduler_factor: float = 0.5  # nuevo_lr = lr * factor
    grad_clip: float = 0.0  # norma máxima del gradiente; 0 = sin recorte
    class_weights: bool = False  # solo clasificación
    augment: bool = False  # solo imágenes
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


class _EarlyStopping:
    """Para si ``patience`` épocas seguidas no bajan ``val_loss`` al menos ``min_delta``."""

    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad_epochs = 0
        self.should_stop = False

    def update(self, val_loss: float) -> bool:
        if math.isnan(val_loss) or val_loss >= self.best - self.min_delta:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
            return False
        self.best = val_loss
        self.bad_epochs = 0
        return True


def _layers(hidden_layers: tuple[int, ...], dropout: float) -> tuple[tuple[int, ...], float]:
    widths = tuple(int(width) for width in hidden_layers)
    if any(width < 1 for width in widths):
        raise ValueError("cada capa oculta necesita al menos 1 neurona")
    rate = float(dropout)
    if not 0.0 <= rate < 1.0:
        raise ValueError("dropout debe estar en [0, 1)")
    return widths, rate


def _mlp(
    n_inputs: int,
    n_outputs: int,
    hidden_layers: tuple[int, ...],
    dropout: float,
    batch_norm: bool = False,
) -> nn.Sequential:
    blocks: list[nn.Module] = []
    previous = n_inputs
    for width in hidden_layers:
        blocks.append(nn.Linear(previous, width))
        if batch_norm:
            blocks.append(nn.BatchNorm1d(width))
        blocks.append(nn.ReLU())
        if dropout > 0:
            blocks.append(nn.Dropout(dropout))
        previous = width
    # Sin activación: CrossEntropyLoss aplica log-softmax, y MSE compara el número crudo.
    blocks.append(nn.Linear(previous, n_outputs))
    return nn.Sequential(*blocks)


class _ImageCNN(nn.Module):
    """Dos convoluciones con pooling y una cabeza densa del tamaño que elija la UI."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        n_outputs: int,
        hidden_layers: tuple[int, ...],
        dropout: float,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if len(input_shape) != 3:
            raise ValueError(
                f"una imagen debe tener forma (canales, alto, ancho); llegó {input_shape}"
            )
        channels, height, width = (int(size) for size in input_shape)
        def conv(c_in: int, c_out: int) -> list[nn.Module]:
            block: list[nn.Module] = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
            if batch_norm:
                block.append(nn.BatchNorm2d(c_out))
            return [*block, nn.ReLU(), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*conv(channels, 16), *conv(16, 32))
        with torch.no_grad():
            flat = int(self.features(torch.zeros(1, channels, height, width)).numel())
        self.head = _mlp(flat, n_outputs, hidden_layers, dropout, batch_norm)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.flatten(self.features(x), 1))


def build_model(
    kind: Kind,
    input_shape: tuple[int, ...],
    n_outputs: int,
    hidden_layers: tuple[int, ...] = (64, 32),
    dropout: float = 0.1,
    batch_norm: bool = False,
) -> nn.Module:
    """Devuelve un ``torch.nn.Module``: MLP si ``kind == "tabular"``, CNN si ``"image"``."""
    if kind not in ("tabular", "image"):
        raise ValueError("kind debe ser 'tabular' o 'image'")
    if int(n_outputs) < 1:
        raise ValueError("n_outputs debe ser >= 1")
    shape = tuple(int(size) for size in input_shape)
    if not shape or any(size < 1 for size in shape):
        raise ValueError(f"input_shape inválida: {input_shape}")
    widths, rate = _layers(tuple(hidden_layers), dropout)
    outputs = int(n_outputs)
    if kind == "tabular":
        model: nn.Module = nn.Sequential(
            nn.Flatten(), _mlp(int(np.prod(shape)), outputs, widths, rate, bool(batch_norm))
        )
    else:
        model = _ImageCNN(shape, outputs, widths, rate, bool(batch_norm))
    model.model_config = {  # type: ignore[attr-defined]
        "kind": kind,
        "input_shape": shape,
        "n_outputs": outputs,
        "hidden_layers": widths,
        "dropout": rate,
        "batch_norm": bool(batch_norm),
    }
    return model


def _optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    name = str(config.optimizer).lower()
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ValueError("optimizer debe ser 'adam' o 'sgd'")


def _class_weights(y_train: np.ndarray, n_classes: int) -> Tensor:
    """Peso ``n / (k * n_c)`` por clase, calculado solo con Train. Una clase ausente pesa 0."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64).ravel(), minlength=n_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(n_classes, dtype=np.float64)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return torch.as_tensor(weights, dtype=torch.float32)


def _criterion(task: str, weight: Tensor | None = None) -> nn.Module:
    if task == "classification":
        return nn.CrossEntropyLoss(weight=weight)
    if task == "regression":
        return nn.MSELoss()
    raise ValueError("task debe ser 'classification' o 'regression'")


def _run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    task: str,
    grad_clip: float = 0.0,
    augment: Callable[[Tensor], Tensor] | None = None,
    skip_single: bool = False,
) -> tuple[float, float]:
    training = optimizer is not None
    # eval() apaga Dropout. Sin esto, val_loss cambia en cada pasada y no se puede comparar.
    model.train(training)
    loss_sum = 0.0
    correct = 0.0
    sse = 0.0
    samples = 0
    elements = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for features, targets in loader:
            if skip_single and int(features.shape[0]) < 2:
                # BatchNorm en modo train no puede normalizar un lote de 1 fila.
                continue
            features = features.to(device)
            targets = targets.to(device)
            if training:
                # set_to_none evita escribir ceros: backward llena .grad desde cero igual.
                optimizer.zero_grad(set_to_none=True)
                if augment is not None:
                    features = augment(features)
            preds = model(features)
            loss = criterion(preds, targets)
            if training:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            batch = int(features.shape[0])
            # La pérdida del criterio es la media del lote. Pesarla por el tamaño
            # evita que el último lote, más chico, cuente igual que uno lleno.
            loss_sum += float(loss.item()) * batch
            samples += batch
            if task == "classification":
                correct += float((preds.argmax(dim=1) == targets.view(-1)).sum().item())
            else:
                sse += float((preds - targets).pow(2).sum().item())
                elements += int(targets.numel())
    if samples == 0:
        raise ValueError("no hubo filas para esta época")
    if task == "classification":
        metric = correct / samples
    else:
        metric = math.sqrt(sse / elements) if elements else float("nan")
    return loss_sum / samples, metric


def _cpu_state(model: nn.Module) -> dict[str, Tensor]:
    # state_dict() no copia: sus tensores son los pesos vivos. Sin clone, "el mejor"
    # seguiría cambiando en la época siguiente.
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _config_payload(config: TrainConfig) -> dict:
    payload = asdict(config)
    # Un Path no reabre igual en otra máquina. El motor de prueba hace lo mismo.
    payload["checkpoint_path"] = str(config.checkpoint_path)
    payload["hidden_layers"] = tuple(config.hidden_layers)
    return payload


def _save_checkpoint(
    path: Path,
    state: dict[str, Tensor],
    model: nn.Module,
    bundle: DataBundle,
    config: TrainConfig,
    epoch: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": state,
        "model_config": dict(model.model_config),  # type: ignore[attr-defined]
        "train_config": _config_payload(config),
        "preprocessor": bundle.preprocessor.state_dict(),
        "best_epoch": epoch,
        "best_val_loss": val_loss,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(
    bundle: DataBundle,
    config: TrainConfig,
    on_epoch_end: Callable[[EpochLog], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainResult:
    """Entrena con Train, valida con Val, aplica Early Stopping y guarda el mejor checkpoint.

    No lee el Test. La UI lo evalúa después, una sola vez, con ``predict``.
    """
    if config.epochs < 1:
        raise ValueError("epochs debe ser >= 1")
    if config.batch_size < 1:
        raise ValueError("batch_size debe ser >= 1")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate debe ser > 0")
    if config.lr_scheduler not in ("none", "plateau"):
        raise ValueError("lr_scheduler debe ser 'none' o 'plateau'")
    if config.grad_clip < 0:
        raise ValueError("grad_clip debe ser >= 0")
    if config.batch_norm and config.batch_size < 2:
        raise ValueError("batch_norm necesita batch_size >= 2")

    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    model = build_model(
        bundle.kind,
        bundle.input_shape,
        bundle.n_outputs,
        tuple(config.hidden_layers),
        config.dropout,
        config.batch_norm,
    ).to(device)
    loaders = bundle.dataloaders(config.batch_size, seed=config.seed)
    weight = None
    if config.class_weights and bundle.task == "classification":
        weight = _class_weights(bundle.y_train, bundle.n_outputs).to(device)
    criterion = _criterion(bundle.task, weight)
    optimizer = _optimizer(model, config)
    scheduler = None
    if config.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.scheduler_factor, patience=config.scheduler_patience
        )
    augment = None
    if config.augment and bundle.kind == "image":
        from data_manager import augment_images

        augment = augment_images
    stopper = _EarlyStopping(config.patience, config.min_delta)
    path = Path(config.checkpoint_path)

    best_state = _cpu_state(model)
    best_epoch = 0
    best_val_loss = math.inf
    history: list[EpochLog] = []
    stopped_early = False

    try:
        for epoch in range(1, config.epochs + 1):
            if should_stop is not None and should_stop():
                stopped_early = True
                break
            started = time.perf_counter()
            train_loss, _train_metric = _run_epoch(
                model, loaders["train"], criterion, optimizer, device, bundle.task,
                grad_clip=config.grad_clip, augment=augment, skip_single=config.batch_norm,
            )
            val_loss, val_metric = _run_epoch(
                model, loaders["val"], criterion, None, device, bundle.task
            )
            if scheduler is not None:
                scheduler.step(val_loss)
            is_best = stopper.update(val_loss)
            if is_best:
                best_state = _cpu_state(model)
                best_epoch = epoch
                best_val_loss = val_loss
                _save_checkpoint(path, best_state, model, bundle, config, epoch, val_loss)
            record = EpochLog(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_metric=val_metric,
                is_best=is_best,
                seconds=time.perf_counter() - started,
            )
            history.append(record)
            if on_epoch_end is not None:
                on_epoch_end(record)
            if stopper.should_stop:
                stopped_early = True
                break
    finally:
        # Aunque alguien corte a la mitad, nos quedamos con la mejor val_loss,
        # no con la última época.
        model.load_state_dict(best_state)
        model.eval()

    if len(history) < config.epochs:
        stopped_early = True
    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        stopped_early=stopped_early,
        checkpoint_path=path,
    )


def predict(
    model: nn.Module,
    X: np.ndarray,
    task: TaskName,
    batch_size: int = 256,
) -> np.ndarray:
    """Clasificación → probabilidades ``(N, n_clases)``; regresión → ``(N, 1)`` estandarizado."""
    if task not in ("classification", "regression"):
        raise ValueError("task debe ser 'classification' o 'regression'")
    features = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    if features.shape[0] == 0:
        columns = int(getattr(model, "model_config", {}).get("n_outputs", 1))
        return np.empty((0, columns), dtype=np.float32)
    device = next(model.parameters()).device
    model.eval()
    pieces: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, features.shape[0], batch_size):
            logits = model(features[start : start + batch_size].to(device))
            if task == "classification":
                pieces.append(torch.softmax(logits, dim=1).cpu())
            else:
                if logits.ndim == 1:
                    logits = logits.unsqueeze(1)
                pieces.append(logits.cpu())
    return torch.cat(pieces, dim=0).numpy()


def load_checkpoint(path: str | Path, device: str | None = None):
    """Devuelve ``(modelo, checkpoint_dict)`` a partir de un ``.pt`` guardado por :func:`train`."""
    try:
        blob = torch.load(path, map_location=device or "cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device or "cpu")
    config = blob.get("model_config") or {}
    required = ("kind", "input_shape", "n_outputs", "hidden_layers", "dropout")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"el checkpoint no trae model_config ({', '.join(missing)})")
    model = build_model(
        config["kind"],
        tuple(config["input_shape"]),
        int(config["n_outputs"]),
        tuple(config["hidden_layers"]),
        float(config["dropout"]),
        bool(config.get("batch_norm", False)),  # checkpoints viejos no traen la clave
    )
    model.load_state_dict(blob["model_state"])
    model.to(device or "cpu")
    model.eval()
    return model, blob
