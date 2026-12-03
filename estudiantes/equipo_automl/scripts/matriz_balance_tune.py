"""Matriz controlada: class_weight × (fixed | auto_tune) en varios CSV.

Throwaway de decisión. Semilla 42.

Decisiones antes de medir:
  * auto_tune no mezcla none/balanced (val_loss incomparable entre modos).
  * Clasificación compuesto = 0.4*acc + 0.3*f1_macro + 0.3*minority_recall.
  * Regresión: class_weight no aplica; compuesto = clip(R², 0, 1).
  * Ruido: margen < 0.01 → empate práctico.
  * Tablas grandes: menos trials/epochs de búsqueda.

    python3 scripts/matriz_balance_tune.py
    python3 scripts/matriz_balance_tune.py --only air,credit
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
import trainer_engine as engine  # noqa: E402

DATASETS: dict[str, dict[str, Any]] = {
    "adult": {
        "csv": ROOT / "datasets/adult/adult.csv",
        "target": "income",
        "task": "classification",
        "fixed_epochs": 25,
        "batch": 128,
        "search_epochs": 8,
        "final_epochs": 25,
        "max_trials": 4,
    },
    "car": {
        "csv": ROOT / "datasets/car_evaluation/car.csv",
        "target": "class",
        "task": "classification",
        "fixed_epochs": 60,
        "batch": 64,
        "search_epochs": 20,
        "final_epochs": 60,
        "max_trials": 8,
    },
    "dropout": {
        "csv": ROOT / "datasets/student_dropout/data.csv",
        "target": "Target",
        "task": "classification",
        "fixed_epochs": 40,
        "batch": 64,
        "search_epochs": 12,
        "final_epochs": 40,
        "max_trials": 8,
    },
    "air": {
        "csv": ROOT / "datasets/air_quality/air_quality.csv",
        "target": "CO(GT)",
        "task": "regression",
        "fixed_epochs": 40,
        "batch": 64,
        "search_epochs": 12,
        "final_epochs": 40,
        "max_trials": 8,
    },
    "credit": {
        "csv": ROOT / "datasets/credit_default/credit_default.csv",
        "target": "default_payment",
        "task": "classification",
        "fixed_epochs": 20,
        "batch": 256,
        "search_epochs": 6,
        "final_epochs": 20,
        "max_trials": 4,
    },
}

SEARCH_AXES = {
    "hidden_layers": [(16,), (64, 32)],
    "learning_rate": [1e-3, 1e-2],
    "dropout": [0.0, 0.1],
}


def _as_class_weights(mode: str | bool) -> bool:
    """Mapea el eje de reporte none|balanced al flag TrainConfig.class_weights."""
    if isinstance(mode, bool):
        return mode
    return str(mode).lower() == "balanced"


def _majority(names: list[str]) -> tuple[str, float]:
    vals, counts = np.unique(np.asarray(names), return_counts=True)
    i = int(counts.argmax())
    return str(vals[i]), float(counts[i] / counts.sum())


def _bundle(spec: dict):
    df = dm.read_csv(spec["csv"])
    return dm.prepare_tabular(
        df,
        target=spec["target"],
        task=spec["task"],
        seed=42,
        scaling="standard",
    )


def _summarize(bundle, result, class_weight: str, mode: str, extra: dict | None = None) -> dict:
    test = metrics.evaluate_test(engine, result.model, bundle)
    if bundle.task == "classification":
        y_names = [bundle.class_names[int(i)] for i in np.asarray(bundle.y_test).ravel()]
        maj, maj_rate = _majority(y_names)
        per = test["per_class"].to_dict(orient="records")
        minority = [r for r in per if r["clase"] != maj]
        min_rec = float(np.mean([r["recall"] for r in minority])) if minority else float("nan")
        acc = float(test["accuracy"])
        f1 = float(test["f1_macro"])
        composite = 0.4 * acc + 0.3 * f1 + 0.3 * min_rec
        out = {
            "task": "classification",
            "mode": mode,
            "class_weight": class_weight,
            "majority_label": maj,
            "majority_rate": maj_rate,
            "best_epoch": result.best_epoch,
            "best_val_loss": float(result.best_val_loss),
            "test_accuracy": acc,
            "test_f1_macro": f1,
            "test_recall_macro": float(test["recall_macro"]),
            "minority_recall": min_rec,
            "gap_pp": (acc - maj_rate) * 100.0,
            "composite": composite,
            "per_class": per,
        }
    else:
        rmse = float(test["rmse"])
        mae = float(test["mae"])
        r2 = float(test["r2"])
        composite = float(max(0.0, min(1.0, r2)))
        out = {
            "task": "regression",
            "mode": mode,
            "class_weight": "n/a",
            "best_epoch": result.best_epoch,
            "best_val_loss": float(result.best_val_loss),
            "test_rmse": rmse,
            "test_mae": mae,
            "test_r2": r2,
            "composite": composite,
        }
    if extra:
        out.update(extra)
    return out


def run_fixed(bundle, spec: dict, class_weight: str, slug: str) -> dict:
    cw = "none" if bundle.task == "regression" else class_weight
    t0 = time.perf_counter()
    result = engine.train(
        bundle,
        engine.TrainConfig(
            learning_rate=1e-3,
            batch_size=spec["batch"],
            epochs=spec["fixed_epochs"],
            optimizer="adam",
            weight_decay=1e-4,
            hidden_layers=(64, 32),
            dropout=0.1,
            patience=max(6, spec["fixed_epochs"] // 5),
            class_weights=_as_class_weights(cw),
            seed=42,
            device="cpu",
            checkpoint_path=ROOT / "checkpoints" / f"matriz_{slug}_fixed_{cw}.pt",
        ),
    )
    row = _summarize(bundle, result, cw, "fixed")
    row["seconds"] = round(time.perf_counter() - t0, 2)
    row["hparams"] = {
        "hidden_layers": [64, 32],
        "learning_rate": 1e-3,
        "dropout": 0.1,
        "batch_size": spec["batch"],
        "class_weight": cw,
    }
    return row


def run_autotune(bundle, spec: dict, class_weight: str, slug: str) -> dict:
    cw = "none" if bundle.task == "regression" else class_weight
    t0 = time.perf_counter()
    keys = list(SEARCH_AXES.keys())
    trials = list(itertools.product(*(SEARCH_AXES[k] for k in keys)))[: spec["max_trials"]]
    best_cfg = None
    best_val = float("inf")
    trial_log = []
    for i, values in enumerate(trials, start=1):
        hp = dict(zip(keys, values))
        cfg = engine.TrainConfig(
            learning_rate=hp["learning_rate"],
            batch_size=min(64, spec["batch"]),
            epochs=spec["search_epochs"],
            optimizer="adam",
            weight_decay=1e-4,
            hidden_layers=hp["hidden_layers"],
            dropout=hp["dropout"],
            patience=max(3, spec["search_epochs"] // 3),
            class_weights=_as_class_weights(cw),
            seed=42,
            device="cpu",
            checkpoint_path=ROOT / "checkpoints" / f"matriz_{slug}_tune_{cw}_t{i}.pt",
        )
        result = engine.train(bundle, cfg)
        trial_log.append(
            {
                "trial": i,
                "hparams": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()}},
                "best_val_loss": float(result.best_val_loss),
            }
        )
        if result.best_val_loss < best_val:
            best_val = float(result.best_val_loss)
            best_cfg = hp
    assert best_cfg is not None
    final = engine.train(
        bundle,
        engine.TrainConfig(
            learning_rate=best_cfg["learning_rate"],
            batch_size=spec["batch"],
            epochs=spec["final_epochs"],
            optimizer="adam",
            weight_decay=1e-4,
            hidden_layers=best_cfg["hidden_layers"],
            dropout=best_cfg["dropout"],
            patience=max(6, spec["final_epochs"] // 5),
            class_weights=_as_class_weights(cw),
            seed=42,
            device="cpu",
            checkpoint_path=ROOT / "checkpoints" / f"matriz_{slug}_tune_{cw}_winner.pt",
        ),
    )
    row = _summarize(
        bundle,
        final,
        cw,
        "auto_tune",
        extra={"search_best_val_loss": best_val, "trials": trial_log},
    )
    row["seconds"] = round(time.perf_counter() - t0, 2)
    row["hparams"] = {
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in best_cfg.items()},
        "batch_size": spec["batch"],
        "class_weight": cw,
    }
    return row


def pick_winners(runs: list[dict]) -> dict[str, Any]:
    by_ds: dict[str, list] = {}
    for r in runs:
        by_ds.setdefault(r["dataset"], []).append(r)

    per_dataset = {}
    for ds, rows in by_ds.items():
        ranked = sorted(rows, key=lambda r: r["composite"], reverse=True)
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        margin = best["composite"] - second["composite"] if second else None
        per_dataset[ds] = {
            "task": best.get("task"),
            "winner_mode": best["mode"],
            "winner_class_weight": best["class_weight"],
            "composite": best["composite"],
            "test_accuracy": best.get("test_accuracy"),
            "test_r2": best.get("test_r2"),
            "minority_recall": best.get("minority_recall"),
            "margin_vs_second": margin,
            "ambiguous": margin is not None and margin < 0.01,
            "hparams": best.get("hparams"),
        }

    recipes: dict[tuple, list[float]] = {}
    for r in runs:
        # regression folds balanced into none
        cw = r["class_weight"] if r["class_weight"] != "n/a" else "none"
        key = (r["mode"], cw)
        recipes.setdefault(key, []).append(r["composite"])
    recipe_means = {f"{mode}/{cw}": float(np.mean(vals)) for (mode, cw), vals in recipes.items()}
    best_recipe = max(recipe_means.items(), key=lambda kv: kv[1])
    return {
        "heuristic": (
            "clf: 0.4*acc+0.3*f1+0.3*min_recall; reg: clip(R2,0,1); "
            "global=mean composite; noise floor 0.01"
        ),
        "per_dataset": per_dataset,
        "recipe_mean_composite": recipe_means,
        "best_global_recipe": {"name": best_recipe[0], "mean_composite": best_recipe[1]},
    }


def _cells_for(bundle, spec: dict) -> list[tuple[str, str]]:
    """(mode, class_weight) cells. Regression skips balanced."""
    if bundle.task == "regression":
        return [("fixed", "none"), ("auto_tune", "none")]
    return [
        ("fixed", "none"),
        ("auto_tune", "none"),
        ("fixed", "balanced"),
        ("auto_tune", "balanced"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="coma-separado: adult,car,dropout,air,credit")
    args = parser.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(DATASETS)

    runs = []
    for name in names:
        spec = DATASETS[name]
        bundle = _bundle(spec)
        print(f"\n######## {name} ({bundle.task}) ########", flush=True)
        for mode, cw in _cells_for(bundle, spec):
            print(f"-- {mode} / {cw}", flush=True)
            if mode == "fixed":
                row = run_fixed(bundle, spec, cw, name)
            else:
                row = run_autotune(bundle, spec, cw, name)
            row["dataset"] = name
            runs.append(row)
            if bundle.task == "classification":
                print(
                    f"   acc={row['test_accuracy']:.3f} f1={row['test_f1_macro']:.3f} "
                    f"min_rec={row['minority_recall']:.3f} comp={row['composite']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"   R2={row['test_r2']:.3f} RMSE={row['test_rmse']:.3f} "
                    f"comp={row['composite']:.3f}",
                    flush=True,
                )

    verdict = pick_winners(runs)
    payload = {
        "seed": 42,
        "decision_rule": verdict["heuristic"],
        "datasets": names,
        "runs": runs,
        "verdict": verdict,
    }
    out_dir = ROOT / "resultados"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "matriz_balance_tune.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# Matriz balance × auto_tune (extendida)",
        "",
        "Semilla 42. auto_tune no mezcla `none`/`balanced`.",
        "Clf compuesto = `0.4*acc + 0.3*f1 + 0.3*min_recall`. Reg = `clip(R²,0,1)`.",
        "",
        "| dataset | task | mode | weight | headline | composite | hparams |",
        "|---|---|---|---|---|---:|---|",
    ]
    for r in runs:
        hp = r.get("hparams") or {}
        hp_s = f"h={hp.get('hidden_layers')} lr={hp.get('learning_rate')} drop={hp.get('dropout')}"
        if r.get("task") == "regression":
            head = f"R²={r['test_r2']:.3f} RMSE={r['test_rmse']:.3f}"
        else:
            head = f"acc={r['test_accuracy']:.3f} f1={r['test_f1_macro']:.3f} min={r['minority_recall']:.3f}"
        lines.append(
            f"| {r['dataset']} | {r.get('task')} | {r['mode']} | {r['class_weight']} | "
            f"{head} | {r['composite']:.3f} | {hp_s} |"
        )
    lines += ["", "## Ganadores por dataset", ""]
    for ds, w in verdict["per_dataset"].items():
        amb = " (empate práctico)" if w["ambiguous"] else ""
        if w.get("task") == "regression":
            detail = f"R²={w.get('test_r2')}"
        else:
            detail = f"acc={w.get('test_accuracy')} min_rec={w.get('minority_recall')}"
        lines.append(
            f"- **{ds}**: `{w['winner_mode']}` + `{w['winner_class_weight']}` "
            f"comp={w['composite']:.3f} {detail}{amb}"
        )
    lines += [
        "",
        "## Mejor receta global (media del compuesto)",
        "",
        f"- **{verdict['best_global_recipe']['name']}** "
        f"(mean={verdict['best_global_recipe']['mean_composite']:.3f})",
        "",
        "Medias por receta:",
        "",
    ]
    for name, mean in sorted(verdict["recipe_mean_composite"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{name}`: {mean:.3f}")
    (out_dir / "matriz_balance_tune.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {out_dir / 'matriz_balance_tune.md'}")


if __name__ == "__main__":
    main()
