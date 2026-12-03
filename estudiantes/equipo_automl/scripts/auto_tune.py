"""Auto-tune Fase A: grid barato sobre TrainConfig (score = best_val_loss).

No usa el test para elegir el ganador. Al final reentrena el mejor config y
evalúa test **una vez**.

    python3 scripts/auto_tune.py --builtin Iris
    python3 scripts/auto_tune.py datasets/iris.csv --target species --max-trials 8

El search es orquestación encima del motor; no modifica ``train``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
import trainer_engine as engine  # noqa: E402

# Producto = 16 trials. weight_decay / batch fijos para caber en el presupuesto.
SEARCH_AXES: dict[str, list[Any]] = {
    "hidden_layers": [(16,), (64, 32)],
    "learning_rate": [1e-3, 1e-2],
    "dropout": [0.0, 0.1],
    "class_weight": ["none", "balanced"],
}
FIXED_DURING_SEARCH = {
    "weight_decay": 1e-4,
    "batch_size": 32,
    "optimizer": "adam",
    "min_delta": 1e-4,
}


def _as_class_weights(mode: str | bool) -> bool:
    """Mapea el eje de reporte none|balanced al flag TrainConfig.class_weights."""
    if isinstance(mode, bool):
        return mode
    return str(mode).lower() == "balanced"


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_") or "dataset"


def _iter_trials(max_trials: int) -> list[dict[str, Any]]:
    keys = list(SEARCH_AXES.keys())
    combos = []
    for values in itertools.product(*(SEARCH_AXES[k] for k in keys)):
        combos.append(dict(zip(keys, values)))
        if len(combos) >= max_trials:
            break
    return combos


def _load_bundle(args: argparse.Namespace):
    if args.builtin:
        return dm.load_builtin(args.builtin, seed=args.seed), args.builtin
    path = args.csv if args.csv.is_absolute() else (Path.cwd() / args.csv).resolve()
    if not path.is_file():
        raise SystemExit(f"No encuentro el CSV: {path}")
    df = dm.read_csv(path)
    target = args.target or df.columns[-1]
    bundle = dm.prepare_tabular(
        df,
        target=target,
        task=args.task,
        seed=args.seed,
        scaling="standard",
    )
    return bundle, path.stem


def run_search(
    bundle,
    label: str,
    *,
    max_trials: int = 16,
    search_epochs: int = 25,
    final_epochs: int = 60,
    seed: int = 42,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir = out_dir or (ROOT / "resultados")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(label)
    trials_spec = _iter_trials(max_trials)
    trial_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    print(f"auto_tune {label}: {len(trials_spec)} trials · search_epochs={search_epochs}")
    for index, hp in enumerate(trials_spec, start=1):
        mode = "none" if bundle.task == "regression" else str(hp.get("class_weight", "none"))
        config_kwargs = {
            **FIXED_DURING_SEARCH,
            "hidden_layers": hp["hidden_layers"],
            "learning_rate": hp["learning_rate"],
            "dropout": hp["dropout"],
            "class_weights": _as_class_weights(mode),
            "epochs": search_epochs,
            "patience": max(4, search_epochs // 4),
            "seed": seed,
            "device": "cpu",
            "checkpoint_path": ckpt_dir / f"autotune_{slug}_t{index}.pt",
        }
        t0 = time.perf_counter()
        result = engine.train(bundle, engine.TrainConfig(**config_kwargs))
        row = {
            "trial": index,
            "hparams": {
                "hidden_layers": list(hp["hidden_layers"]),
                "learning_rate": hp["learning_rate"],
                "dropout": hp["dropout"],
                "class_weight": mode,
                **{k: FIXED_DURING_SEARCH[k] for k in ("weight_decay", "batch_size")},
            },
            "best_epoch": result.best_epoch,
            "best_val_loss": float(result.best_val_loss),
            "epochs_ran": len(result.history),
            "stopped_early": result.stopped_early,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        trial_rows.append(row)
        print(
            f"  [{index}/{len(trials_spec)}] val_loss={row['best_val_loss']:.4f} "
            f"hp={row['hparams']}"
        )
        if best is None or row["best_val_loss"] < best["best_val_loss"]:
            best = {**row, "config_kwargs": config_kwargs, "class_weight_mode": mode}

    assert best is not None
    winner_hp = {k: best["config_kwargs"][k] for k in (
        "hidden_layers", "learning_rate", "dropout", "class_weights",
        "weight_decay", "batch_size", "optimizer", "min_delta",
    )}
    final_config = engine.TrainConfig(
        **winner_hp,
        epochs=final_epochs,
        patience=max(8, final_epochs // 5),
        seed=seed,
        device="cpu",
        checkpoint_path=ckpt_dir / f"autotune_{slug}_winner.pt",
    )
    print(f"retrain winner → {winner_hp}")
    t0 = time.perf_counter()
    winner = engine.train(bundle, final_config)
    test = metrics.evaluate_test(engine, winner.model, bundle)
    keep = ("accuracy", "f1_macro", "recall_macro", "mae", "rmse", "r2", "n_test")
    test_summary = {k: float(test[k]) for k in keep if k in test}

    payload = {
        "dataset": label,
        "task": bundle.task,
        "seed": seed,
        "score": "best_val_loss",
        "search_epochs": search_epochs,
        "final_epochs": final_epochs,
        "n_trials": len(trial_rows),
        "trials": trial_rows,
        "winner": {
            "trial": best["trial"],
            "hparams": best["hparams"],
            "search_best_val_loss": best["best_val_loss"],
            "retrain_best_epoch": winner.best_epoch,
            "retrain_best_val_loss": float(winner.best_val_loss),
            "retrain_seconds": round(time.perf_counter() - t0, 2),
            "test": test_summary,
            "checkpoint": str(final_config.checkpoint_path),
        },
    }
    out_json = out_dir / f"auto_tune_{slug}.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"test={test_summary}")
    print(f"wrote {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", type=Path, help="CSV propio (alternativa a --builtin)")
    parser.add_argument("--builtin", choices=list(dm.BUILTIN_DATASETS), help="dataset incluido")
    parser.add_argument("--target", default=None)
    parser.add_argument("--task", choices=("classification", "regression"), default=None)
    parser.add_argument("--max-trials", type=int, default=16)
    parser.add_argument("--search-epochs", type=int, default=25)
    parser.add_argument("--final-epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.builtin and args.csv is None:
        raise SystemExit("Indica --builtin Iris o una ruta CSV")
    if args.max_trials < 1:
        raise SystemExit("--max-trials debe ser >= 1")
    bundle, label = _load_bundle(args)
    run_search(
        bundle,
        label,
        max_trials=args.max_trials,
        search_epochs=args.search_epochs,
        final_epochs=args.final_epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
