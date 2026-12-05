"""CLI de Auto-Train: envuelve ``busqueda.auto_train`` y evalúa Test una sola vez al final.

    python scripts/auto_tune.py --builtin Iris
    python scripts/auto_tune.py datasets/adult/adult.csv --target income --prioridad no_perder_casos
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import busqueda  # noqa: E402
import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
from presets import load_engine  # noqa: E402


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_") or "dataset"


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
    max_trials: int = 10,
    search_epochs: int = 25,
    final_epochs: int = 60,
    seed: int = 42,
    prioridad: str | None = None,
    method: str = "halving",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Ejecuta ``busqueda.auto_train``, evalúa Test una vez y escribe ``auto_tune_<slug>.json``."""
    eng = load_engine()
    out_dir = Path(out_dir or (ROOT / "resultados"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(label)
    ckpt_path = ckpt_dir / f"autotune_{slug}_winner.pt"

    strategy = busqueda.recommend_search_strategy(bundle, prioridad)
    print(f"auto_train {label}: method={method} · {strategy['explanation']}", flush=True)

    def _on_trial(trial: busqueda.Trial, best: busqueda.Trial) -> None:
        mark = " ← mejor" if trial is best else ""
        val_txt = f"score={trial.score:.4f} val_loss={trial.best_val_loss:.4f}" if trial.scoring != "val_loss" else f"val_loss={trial.best_val_loss:.4f}"
        print(f"  [r{trial.round} #{trial.number}] {val_txt} ep={trial.epochs_run}{mark}", flush=True)

    search = busqueda.auto_train(
        bundle,
        eng,
        prioridad=prioridad,
        n_trials=max_trials,
        search_epochs=search_epochs,
        final_epochs=final_epochs,
        seed=seed,
        train_seed=seed,
        checkpoint_path=ckpt_path,
        on_trial_end=_on_trial,
        method=method,
    )
    assert search.best is not None and search.best_result is not None
    test = metrics.evaluate_test(eng, search.best_result.model, bundle)
    keep = ("accuracy", "f1_macro", "recall_macro", "precision_macro", "mae", "rmse", "r2", "n_test")
    test_summary = {k: float(test[k]) for k in keep if k in test}

    winner_hp = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in search.best.hparams.items()
        if k != "checkpoint_path"
    }
    payload = {
        "dataset": label,
        "task": bundle.task,
        "seed": seed,
        "method": search.meta.get("method", method),
        "scoring": search.meta.get("scoring", "val_loss"),
        "estrategia": strategy,
        "search_epochs": search_epochs,
        "final_epochs": final_epochs,
        "n_trials": len(search.trials),
        "total_epochs": search.meta.get("total_epochs"),
        "epochs_saved": search.meta.get("epochs_saved", 0),
        "trials": [t.row() for t in search.trials],
        "winner": {
            "trial": search.best.number,
            "round": search.best.round,
            "hparams": winner_hp,
            "best_val_loss": search.best.best_val_loss,
            "retrained": bool(search.meta.get("retrained")),
            "retrain_best_epoch": search.meta.get("retrain_best_epoch", search.best.best_epoch),
            "retrain_best_val_loss": search.meta.get("retrain_best_val_loss", search.best.best_val_loss),
            "test": test_summary,
            "checkpoint": str(ckpt_path),
        },
    }
    out_json = out_dir / f"auto_tune_{slug}.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"test={test_summary}")
    print(f"wrote {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", type=Path, help="CSV propio (alternativa a --builtin)")
    parser.add_argument("--builtin", choices=list(dm.BUILTIN_DATASETS), help="dataset incluido")
    parser.add_argument("--target", default=None)
    parser.add_argument("--task", choices=("classification", "regression"), default=None)
    parser.add_argument("--max-trials", type=int, default=10)
    parser.add_argument("--search-epochs", type=int, default=25)
    parser.add_argument("--final-epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prioridad", choices=("no_perder_casos", "no_falsas_alarmas", "equilibrio"), default=None)
    parser.add_argument("--method", choices=("halving", "random"), default="halving")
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
        prioridad=args.prioridad,
        method=args.method,
    )


if __name__ == "__main__":
    main()
