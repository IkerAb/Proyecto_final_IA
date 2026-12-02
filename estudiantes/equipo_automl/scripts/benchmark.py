"""Benchmarks reproducibles sobre los datasets incluidos — Integrante 3.

Entrena cada dataset con los hiperparámetros de ``presets.PRESETS``, evalúa una sola vez en su
Test Set aislado y guarda ``resultados/benchmarks.json`` y ``resultados/benchmarks.md`` (este
último se muestra en la pestaña *Benchmarks* de la app).

    python scripts/benchmark.py                      # todos los datasets
    python scripts/benchmark.py --dataset Iris       # solo uno
    python scripts/benchmark.py --seeds 1 2 3 4 5    # media ± desviación sobre 5 semillas

Con varias semillas cambian tanto la partición 80/10/10 como la inicialización de la red, así
que la desviación estándar dice cuánto del resultado es suerte. Con Iris (15 ejemplos en Test)
un solo acierto mueve la accuracy 6.7 puntos.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
from presets import PRESETS, load_engine  # noqa: E402


def run(
    datasets: list[str] | None = None,
    out_dir: Path = ROOT / "resultados",
    epochs: int | None = None,
    seeds: list[int] | None = None,
) -> list[dict]:
    """Una fila por dataset. Con varias ``seeds``, ``test`` es la media y ``test_desv`` la desviación."""
    engine = load_engine()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in datasets or list(dm.BUILTIN_DATASETS):
        base = dict(PRESETS[name])
        if epochs is not None:
            base["epochs"] = epochs
        runs = []
        for seed in seeds or [base["seed"]]:
            hp = {**base, "seed": seed}
            bundle = dm.load_builtin(name, seed=seed)
            config = engine.TrainConfig(**hp, checkpoint_path=ROOT / "checkpoints" / f"bench_{_slug(name)}.pt")
            t0 = time.time()
            result = engine.train(bundle, config)
            res = metrics.evaluate_test(engine, result.model, bundle)
            runs.append(
                {
                    "semilla": seed,
                    "epocas_corridas": len(result.history),
                    "mejor_epoca": result.best_epoch,
                    "early_stopping": result.stopped_early,
                    "segundos": round(time.time() - t0, 1),
                    "test": {k: float(res[k]) for k in _metric_keys(bundle.task)},
                }
            )
        keys = _metric_keys(bundle.task)
        rows.append(
            {
                "dataset": name,
                "tarea": bundle.task,
                "particiones": bundle.split.sizes(),
                "hiperparametros": {**base, "hidden_layers": list(base["hidden_layers"])},
                "semillas": [r["semilla"] for r in runs],
                "epocas_corridas": round(statistics.mean(r["epocas_corridas"] for r in runs), 1),
                "mejor_epoca": round(statistics.mean(r["mejor_epoca"] for r in runs), 1),
                "early_stopping": all(r["early_stopping"] for r in runs),
                "segundos": round(sum(r["segundos"] for r in runs), 1),
                "test": {k: round(statistics.mean(r["test"][k] for r in runs), 4) for k in keys},
                "test_desv": {k: round(statistics.pstdev(r["test"][k] for r in runs), 4) for k in keys},
                "corridas": [{**r, "test": {k: round(v, 4) for k, v in r["test"].items()}} for r in runs],
            }
        )
        print(f"{name}: {rows[-1]['test']} ± {rows[-1]['test_desv']}")
    (out_dir / "benchmarks.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (out_dir / "benchmarks.md").write_text(_markdown(rows))
    return rows


def _metric_keys(task: str) -> list[str]:
    return ["accuracy", "f1_macro"] if task == "classification" else ["mae", "rmse", "r2"]


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def _markdown(rows: list[dict]) -> str:
    lines = [
        "| Dataset | Tarea | Train/Val/Test | Semillas | Épocas (mejor) | Early stop | Métricas en Test |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        p = r["particiones"]
        many = len(r["semillas"]) > 1
        desv = r.get("test_desv", {})
        m = " · ".join(f"{k} {v}" + (f" ± {desv[k]}" if many and k in desv else "") for k, v in r["test"].items())
        lines.append(
            f"| {r['dataset']} | {r['tarea']} | {p['train']}/{p['val']}/{p['test']} | {len(r['semillas'])} | "
            f"{r['epocas_corridas']} ({r['mejor_epoca']}) | {'sí' if r['early_stopping'] else 'no'} | {m} |"
        )
    if any(len(r["semillas"]) > 1 for r in rows):
        lines.append("\nCon varias semillas: media ± desviación estándar; épocas = promedio.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", choices=list(dm.BUILTIN_DATASETS))
    parser.add_argument("--epochs", type=int, help="sobrescribe las épocas máximas de los presets")
    parser.add_argument("--seeds", type=int, nargs="+", help="semillas (partición + entrenamiento); por defecto, la del preset")
    args = parser.parse_args()
    run(args.dataset, epochs=args.epochs, seeds=args.seeds)
