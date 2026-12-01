"""Prueba el motor sin abrir la interfaz.

Entrena pocas épocas, imprime la pérdida en cada una, evalúa el test una sola
vez y reabre el checkpoint para comprobar que las salidas coinciden.

    python3 scripts/probar_motor.py
    python3 scripts/probar_motor.py --dataset "Wine Quality (tinto)"
    python3 scripts/probar_motor.py --dataset "MNIST (2000 imágenes)" --epochs 2

No usa Gradio. Los hiperparámetros de aquí son cortos, para ver el bucle.
Los de la interfaz siguen en presets.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
import trainer_engine as engine  # noqa: E402

# Pocas épocas a propósito: esto es para ver el bucle, no para el benchmark.
CORTOS: dict[str, dict] = {
    "Iris": {
        "learning_rate": 1e-2,
        "batch_size": 16,
        "epochs": 12,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "hidden_layers": (16,),
        "dropout": 0.0,
        "patience": 12,
        "min_delta": 1e-4,
        "seed": 0,
    },
    "Wine Quality (tinto)": {
        "learning_rate": 1e-2,
        "batch_size": 64,
        "epochs": 8,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "hidden_layers": (32,),
        "dropout": 0.0,
        "patience": 8,
        "min_delta": 1e-4,
        "seed": 1,
    },
    "MNIST (2000 imágenes)": {
        "learning_rate": 1e-3,
        "batch_size": 64,
        "epochs": 2,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "hidden_layers": (64,),
        "dropout": 0.0,
        "patience": 2,
        "min_delta": 1e-4,
        "seed": 0,
    },
}


def _metric_label(task: str) -> str:
    return "acc val" if task == "classification" else "rmse val"


def _line(record, task: str) -> str:
    mark = "  mejor" if record.is_best else ""
    return (
        f"{record.epoch:5d}  {record.train_loss:8.4f}  {record.val_loss:8.4f}  "
        f"{record.val_metric:7.3f}  {record.seconds:5.2f}s{mark}"
    )


def run(name: str, epochs: int | None = None) -> engine.TrainResult:
    if name not in CORTOS:
        known = ", ".join(CORTOS)
        raise SystemExit(f"Dataset desconocido: {name}. Opciones: {known}")

    hp = dict(CORTOS[name])
    if epochs is not None:
        hp["epochs"] = epochs
        hp["patience"] = max(hp["patience"], epochs)
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = ROOT / "checkpoints" / f"prueba_{slug}.pt"

    bundle = dm.load_builtin(name, seed=hp["seed"])
    sizes = bundle.split.sizes()
    print(
        f"\n{name} · {bundle.task} · {bundle.kind}\n"
        f"entrada {list(bundle.input_shape)} · salidas {bundle.n_outputs}\n"
        f"Train {sizes['train']} · Val {sizes['val']} · Test {sizes['test']} "
        f"(el test no entra al entrenamiento)\n"
    )
    print(f"{'época':>5}  {'train':>8}  {'val':>8}  {_metric_label(bundle.task):>7}  tiempo")

    result = engine.train(
        bundle,
        engine.TrainConfig(**hp, checkpoint_path=path, device="cpu"),
        on_epoch_end=lambda record: print(_line(record, bundle.task)),
    )

    first, last = result.history[0], result.history[-1]
    direction = "bajó" if last.train_loss < first.train_loss else "no bajó"
    print(
        f"\nPérdida de train {direction}: {first.train_loss:.4f} → {last.train_loss:.4f}\n"
        f"Mejor época {result.best_epoch} · val_loss {result.best_val_loss:.4f} · "
        f"early stopping {'sí' if result.stopped_early else 'no'}"
    )

    test = metrics.evaluate_test(engine, result.model, bundle)
    if bundle.task == "classification":
        print(
            f"Test, una vez: accuracy {test['accuracy']:.3f} · "
            f"F1 macro {test['f1_macro']:.3f} · n={test['n_test']}"
        )
        names = list(bundle.class_names)
        sample = min(3, len(bundle.y_test))
        proba = test["proba"][:sample]
        print("Primeras predicciones del test:")
        for i in range(sample):
            guess = int(proba[i].argmax())
            real = int(bundle.y_test[i])
            print(f"  real {names[real]:<16} predicho {names[guess]:<16} p={proba[i, guess]:.2f}")
    else:
        print(
            f"Test, una vez, en la escala original: "
            f"MAE {test['mae']:.3f} · RMSE {test['rmse']:.3f} · R² {test['r2']:.3f} · n={test['n_test']}"
        )

    reloaded, blob = engine.load_checkpoint(path)
    sample_x = torch.as_tensor(np.asarray(bundle.X_test[:4]), dtype=torch.float32)
    with torch.inference_mode():
        left = result.model(sample_x)
        right = reloaded(sample_x)
    if not torch.allclose(left.cpu(), right, atol=1e-5):
        raise SystemExit("El checkpoint recargado no reproduce las salidas del modelo.")
    print(
        f"Checkpoint {path.name}: época {blob['best_epoch']}, "
        f"preprocesador {blob['preprocessor'].get('type', '?')}, salidas iguales al reabrir."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="Iris", choices=list(CORTOS))
    parser.add_argument("--epochs", type=int, help="cuántas épocas correr (por defecto, las cortas de cada dataset)")
    args = parser.parse_args()
    run(args.dataset, args.epochs)


if __name__ == "__main__":
    main()
