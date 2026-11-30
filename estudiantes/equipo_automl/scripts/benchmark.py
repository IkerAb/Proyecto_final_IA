"""Benchmarks reproducibles sobre los datasets incluidos — Integrante 3.

Entrena cada dataset con los hiperparámetros de ``presets.PRESETS``, evalúa una sola vez en su
Test Set aislado y guarda ``resultados/benchmarks.json`` y ``resultados/benchmarks.md`` (este
último se muestra en la pestaña *Benchmarks* de la app).

    python scripts/benchmark.py                      # todos los datasets
    python scripts/benchmark.py --dataset Iris       # solo uno
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
from presets import PRESETS, load_engine  # noqa: E402


def run(datasets: list[str] | None = None, out_dir: Path = ROOT / "resultados", epochs: int | None = None) -> list[dict]:
    engine = load_engine()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in datasets or list(dm.BUILTIN_DATASETS):
        hp = dict(PRESETS[name])
        if epochs is not None:
            hp["epochs"] = epochs
        bundle = dm.load_builtin(name, seed=hp["seed"])
        config = engine.TrainConfig(**hp, checkpoint_path=ROOT / "checkpoints" / f"bench_{_slug(name)}.pt")
        t0 = time.time()
        result = engine.train(bundle, config)
        res = metrics.evaluate_test(engine, result.model, bundle)
        rows.append(
            {
                "dataset": name,
                "tarea": bundle.task,
                "particiones": bundle.split.sizes(),
                "hiperparametros": {**hp, "hidden_layers": list(hp["hidden_layers"])},
                "epocas_corridas": len(result.history),
                "mejor_epoca": result.best_epoch,
                "early_stopping": result.stopped_early,
                "segundos": round(time.time() - t0, 1),
                "test": {k: round(float(res[k]), 4) for k in _metric_keys(bundle.task)},
            }
        )
        print(f"{name}: {rows[-1]['test']}")
    (out_dir / "benchmarks.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (out_dir / "benchmarks.md").write_text(_markdown(rows))
    return rows


def _metric_keys(task: str) -> list[str]:
    return ["accuracy", "f1_macro"] if task == "classification" else ["mae", "rmse", "r2"]


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def _markdown(rows: list[dict]) -> str:
    lines = [
        "| Dataset | Tarea | Train/Val/Test | Épocas (mejor) | Early stop | Métricas en Test |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        p = r["particiones"]
        m = " · ".join(f"{k} {v}" for k, v in r["test"].items())
        lines.append(
            f"| {r['dataset']} | {r['tarea']} | {p['train']}/{p['val']}/{p['test']} | "
            f"{r['epocas_corridas']} ({r['mejor_epoca']}) | {'sí' if r['early_stopping'] else 'no'} | {m} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", choices=list(dm.BUILTIN_DATASETS))
    parser.add_argument("--epochs", type=int, help="sobrescribe las épocas máximas de los presets")
    args = parser.parse_args()
    run(args.dataset, epochs=args.epochs)
