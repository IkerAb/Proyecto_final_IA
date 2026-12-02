"""Búsqueda aleatoria de hiperparámetros desde la terminal.

Elige la mejor combinación solo con Validation y después evalúa Test **una vez** con el
ganador. Guarda ``resultados/busqueda_<dataset>.json`` y ``.md``.

    python scripts/busqueda_hparams.py --dataset Iris --trials 15
    python scripts/busqueda_hparams.py --dataset "MNIST (2000 imágenes)" --trials 8 --epochs 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
from busqueda import random_search, trials_table  # noqa: E402
from presets import PRESETS, load_engine  # noqa: E402


def run(dataset: str, n_trials: int, epochs: int | None, seed: int, out_dir: Path = ROOT / "resultados") -> dict:
    engine = load_engine()
    base = dict(PRESETS[dataset])
    if epochs is not None:
        base["epochs"] = epochs
    bundle = dm.load_builtin(dataset, seed=base["seed"])
    slug = "".join(c if c.isalnum() else "_" for c in dataset.lower()).strip("_")

    def report(trial, best):
        mark = " ← mejor" if trial is best else ""
        print(f"  intento {trial.number:>2}/{n_trials}: val_loss {trial.best_val_loss:.4f}{mark}", flush=True)

    print(f"{dataset}: {n_trials} intentos (criterio: menor pérdida de Validation)")
    search = random_search(
        bundle, engine, base, n_trials=n_trials, seed=seed,
        checkpoint_path=ROOT / "checkpoints" / f"automl_{slug}.pt", on_trial_end=report,
    )
    table = trials_table(search.trials)
    print(table.to_string(index=False))

    # Test se evalúa una sola vez, con el ganador
    res = metrics.evaluate_test(engine, search.best_result.model, bundle)
    keys = ["accuracy", "f1_macro"] if bundle.task == "classification" else ["mae", "rmse", "r2"]
    test = {k: round(float(res[k]), 4) for k in keys}
    print(f"Ganador: intento {search.best.number} · Test: {test}")

    best_hp = {**search.best.hparams, "hidden_layers": list(search.best.hparams["hidden_layers"])}
    payload = {"dataset": dataset, **search.meta, "mejor_intento": search.best.number,
               "mejores_hiperparametros": best_hp, "test": test,
               "intentos": table.to_dict(orient="records")}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"busqueda_{slug}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    md = [f"## Búsqueda de hiperparámetros · {dataset}", "",
          f"{len(search.trials)} intentos aleatorios, elegidos por menor pérdida de Validation. "
          f"Test (evaluado una vez con el ganador): " + " · ".join(f"{k} {v}" for k, v in test.items()), "",
          _md_table(table)]
    (out_dir / f"busqueda_{slug}.md").write_text("\n".join(md) + "\n")
    return payload


def _md_table(df) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(dm.BUILTIN_DATASETS), default="Iris")
    parser.add_argument("--trials", type=int, default=10, help="número de combinaciones a probar")
    parser.add_argument("--epochs", type=int, default=None, help="épocas máximas por intento (por defecto, las del preset)")
    parser.add_argument("--seed", type=int, default=0, help="semilla del sorteo de hiperparámetros")
    args = parser.parse_args()
    run(args.dataset, args.trials, args.epochs, args.seed)


if __name__ == "__main__":
    main()
