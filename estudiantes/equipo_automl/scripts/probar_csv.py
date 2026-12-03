"""Entrena un CSV propio (no builtin) sin Gradio.

Ejemplo — Student Performance (UCI), nota final G3 como regresión,
sin usar las notas parciales G1/G2::

    python3 scripts/probar_csv.py \\
        datasets/student_performance/student-mat.csv \\
        --target G3 --task regression --exclude G1,G2 --epochs 40

El ZIP de Kaggle/UCI a veces trae otro ZIP adentro: hay que apuntar al CSV,
no al .zip (un ZIP entra por la ruta de imágenes).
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


def _parse_exclude(text: str | None) -> tuple[str, ...]:
    if not text:
        return ()
    return tuple(p.strip() for p in text.split(",") if p.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="ruta al CSV (no al ZIP envoltorio)")
    parser.add_argument("--target", default=None, help="columna objetivo (default: última)")
    parser.add_argument("--task", choices=("classification", "regression"), default=None)
    parser.add_argument("--exclude", default="", help="columnas a quitar, separadas por coma")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", default="64,32", help="capas ocultas, ej. 64,32 o vacío")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_path = args.csv if args.csv.is_absolute() else (Path.cwd() / args.csv).resolve()
    if not csv_path.is_file():
        raise SystemExit(f"No encuentro el CSV: {csv_path}")

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip()) if args.hidden.strip() else ()
    exclude = _parse_exclude(args.exclude)
    bundle = dm.prepare_dataset(
        csv_path,
        target=args.target,
        task=args.task,
        seed=args.seed,
        exclude_columns=exclude,
        scaling="standard",
    )
    sizes = bundle.split.sizes()
    slug = csv_path.stem.lower().replace(" ", "_")
    ckpt = ROOT / "checkpoints" / f"prueba_csv_{slug}.pt"

    print(
        f"\n{csv_path.name} · {bundle.task} · {bundle.kind}\n"
        f"entrada {list(bundle.input_shape)} · salidas {bundle.n_outputs}\n"
        f"Train {sizes['train']} · Val {sizes['val']} · Test {sizes['test']}\n"
        f"exclude={exclude or '—'}\n"
    )
    print(f"{'época':>5}  {'train':>8}  {'val':>8}  {'metric':>7}  tiempo")

    result = engine.train(
        bundle,
        engine.TrainConfig(
            learning_rate=args.lr,
            batch_size=32,
            epochs=args.epochs,
            optimizer="adam",
            weight_decay=1e-4,
            hidden_layers=hidden,
            dropout=0.1,
            patience=max(8, args.epochs // 5),
            min_delta=1e-4,
            seed=args.seed,
            device="cpu",
            checkpoint_path=ckpt,
        ),
        on_epoch_end=lambda r: print(
            f"{r.epoch:5d}  {r.train_loss:8.4f}  {r.val_loss:8.4f}  "
            f"{r.val_metric:7.3f}  {r.seconds:5.2f}s"
            + ("  mejor" if r.is_best else "")
        ),
    )

    test = metrics.evaluate_test(engine, result.model, bundle)
    print(
        f"\nMejor época {result.best_epoch} · val_loss {result.best_val_loss:.4f} · "
        f"early stopping {'sí' if result.stopped_early else 'no'}"
    )
    if bundle.task == "classification":
        print(f"Test: accuracy {test['accuracy']:.3f} · F1 macro {test['f1_macro']:.3f} · n={test['n_test']}")
    else:
        print(
            f"Test (escala original): MAE {test['mae']:.3f} · RMSE {test['rmse']:.3f} · "
            f"R² {test['r2']:.3f} · n={test['n_test']}"
        )

    reloaded, blob = engine.load_checkpoint(ckpt)
    sample_x = torch.as_tensor(np.asarray(bundle.X_test[:4]), dtype=torch.float32)
    with torch.inference_mode():
        left = result.model(sample_x)
        right = reloaded(sample_x)
    if not torch.allclose(left.cpu(), right, atol=1e-5):
        raise SystemExit("El checkpoint recargado no reproduce las salidas del modelo.")
    print(f"Checkpoint {ckpt.name}: época {blob['best_epoch']}, salidas iguales al reabrir.")


if __name__ == "__main__":
    main()
