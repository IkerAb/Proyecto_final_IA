"""Benchmark controlado de AutoML: fixed vs random_search vs successive_halving.

Compara calidad en Test (evaluado una sola vez por método), épocas totales, segundos de CPU
e impacto de cada hiperparámetro en Validation sobre datasets tabulares reales y builtins.

    python scripts/benchmark_automl.py --datasets wine,car,dropout,air,adult --seeds 42
    python scripts/benchmark_automl.py --datasets iris,wine --trials 6 --search-epochs 12 --final-epochs 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import busqueda  # noqa: E402
import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
from presets import DEFAULT_HPARAMS, load_engine  # noqa: E402

CATALOG: dict[str, dict[str, Any]] = {
    "iris": {"builtin": "Iris"},
    "wine": {"builtin": "Wine Quality (tinto)"},
    "mnist": {"builtin": "MNIST (2000 imágenes)"},
    "car": {"csv": ROOT / "datasets/car_evaluation/car.csv", "target": "class", "task": "classification"},
    "dropout": {"csv": ROOT / "datasets/student_dropout/data.csv", "target": "Target", "task": "classification"},
    "air": {"csv": ROOT / "datasets/air_quality/air_quality.csv", "target": "CO(GT)", "task": "regression"},
    "adult": {"csv": ROOT / "datasets/adult/adult.csv", "target": "income", "task": "classification"},
    "credit": {"csv": ROOT / "datasets/credit_default/credit_default.csv", "target": "default_payment", "task": "classification"},
}


def _load_bundle(key: str, seed: int) -> tuple[dm.DataBundle, str]:
    spec = CATALOG[key]
    if "builtin" in spec:
        return dm.load_builtin(spec["builtin"], seed=seed), spec["builtin"]
    df = dm.read_csv(spec["csv"])
    bundle = dm.prepare_tabular(df, target=spec["target"], task=spec["task"], seed=seed)
    return bundle, key


def _composite_and_metrics(bundle: dm.DataBundle, test_res: dict[str, Any]) -> tuple[float, dict[str, float]]:
    if bundle.task == "classification":
        acc = float(test_res["accuracy"])
        f1 = float(test_res["f1_macro"])
        min_rec = float(test_res["per_class"]["recall"].min())
        comp = 0.4 * acc + 0.3 * f1 + 0.3 * min_rec
        return round(comp, 4), {
            "accuracy": round(acc, 4),
            "f1_macro": round(f1, 4),
            "min_recall": round(min_rec, 4),
        }
    rmse = float(test_res["rmse"])
    mae = float(test_res["mae"])
    r2 = float(test_res["r2"])
    comp = max(0.0, min(1.0, r2))
    return round(comp, 4), {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def _headline_str(bundle: dm.DataBundle, m: dict[str, float]) -> str:
    if bundle.task == "classification":
        return f"acc={m['accuracy']:.3f} f1={m['f1_macro']:.3f} min_rec={m['min_recall']:.3f}"
    return f"R2={m['r2']:.3f} RMSE={m['rmse']:.3f}"


def _format_hparams(hp: dict[str, Any]) -> str:
    layers = "-".join(map(str, hp.get("hidden_layers", ()))) or "lineal"
    parts = [
        f"lr={hp.get('learning_rate', 0):.2e}",
        f"b={hp.get('batch_size')}",
        f"h=[{layers}]",
        f"drop={hp.get('dropout')}",
    ]
    if hp.get("optimizer", "adam") != "adam":
        parts.append(f"opt={hp['optimizer']}")
    if hp.get("class_weights"):
        parts.append("cw=sí")
    if hp.get("batch_norm"):
        parts.append("BN")
    if hp.get("lr_scheduler", "none") != "none":
        parts.append(f"sched={hp['lr_scheduler']}")
    if float(hp.get("grad_clip", 0.0) or 0.0) > 0:
        parts.append(f"clip={hp['grad_clip']}")
    return " ".join(parts)


def run(
    datasets: Sequence[str] = ("wine", "car", "dropout", "air"),
    *,
    seeds: Sequence[int] = (42,),
    n_trials: int = 9,
    search_epochs: int = 18,
    final_epochs: int = 45,
    out_dir: Path = ROOT / "resultados",
    include_optimizer: bool = True,
    include_grad_clip: bool = True,
    tune_batch_size: bool = False,
) -> dict[str, Any]:
    """Corre fixed, random_search y successive_halving sobre los mismos splits y semillas."""
    eng = load_engine()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    param_impacts: dict[str, list[dict[str, Any]]] = {}

    with tempfile.TemporaryDirectory(prefix="automl_bench_") as tmp:
        tmp_dir = Path(tmp)
        for key in datasets:
            if key not in CATALOG:
                raise ValueError(f"Dataset desconocido: {key} (disponibles: {', '.join(CATALOG)})")
            for seed in seeds:
                bundle, label = _load_bundle(key, int(seed))
                strategy = busqueda.recommend_search_strategy(bundle)
                space = busqueda.build_search_space(
                    bundle,
                    class_weights_mode=strategy["class_weights_mode"],
                    include_optimizer=include_optimizer,
                    include_grad_clip=include_grad_clip,
                    tune_batch_size=tune_batch_size,
                )
                base_fixed = busqueda._baseline_hparams(
                    {
                        **DEFAULT_HPARAMS,
                        "batch_size": int(strategy["batch_size"]),
                        "epochs": int(final_epochs),
                        "seed": int(seed),
                        "class_weights": strategy["imbalance_ratio"] >= 3.0 and bundle.task == "classification",
                        "augment": bundle.kind == "image",
                    },
                    space,
                )

                print(f"\n=== {label} (seed={seed}, n_train={len(bundle.y_train)}, scoring={strategy['scoring']}) ===", flush=True)

                # 1) Fixed baseline
                t0 = time.perf_counter()
                fixed_res = eng.train(
                    bundle,
                    eng.TrainConfig(**base_fixed, checkpoint_path=tmp_dir / f"{key}_s{seed}_fixed.pt"),
                )
                fixed_sec = round(time.perf_counter() - t0, 2)
                fixed_eval = metrics.evaluate_test(eng, fixed_res.model, bundle)
                fixed_comp, fixed_m = _composite_and_metrics(bundle, fixed_eval)
                fixed_ep = len(fixed_res.history)
                print(f"  [fixed]   comp={fixed_comp:.4f} ({_headline_str(bundle, fixed_m)}) · {fixed_ep} ep · {fixed_sec:.1f}s", flush=True)

                # 2) Flat Random Search (auto_train method='random')
                rand_res = busqueda.auto_train(
                    bundle,
                    eng,
                    n_trials=int(n_trials),
                    search_epochs=int(search_epochs),
                    final_epochs=int(final_epochs),
                    seed=int(seed),
                    train_seed=int(seed),
                    checkpoint_path=tmp_dir / f"{key}_s{seed}_random.pt",
                    method="random",
                    include_optimizer=include_optimizer,
                    include_grad_clip=include_grad_clip,
                    tune_batch_size=tune_batch_size,
                )
                rand_eval = metrics.evaluate_test(eng, rand_res.best_result.model, bundle)
                rand_comp, rand_m = _composite_and_metrics(bundle, rand_eval)
                rand_ep = int(rand_res.meta.get("total_epochs", 0))
                rand_sec = float(rand_res.meta.get("total_seconds", 0.0))
                print(f"  [random]  comp={rand_comp:.4f} ({_headline_str(bundle, rand_m)}) · {rand_ep} ep · {rand_sec:.1f}s", flush=True)

                # Sensibilidad sin sesgo sobre los trials de búsqueda plana
                for item in busqueda.analyze_trials(rand_res.trials):
                    param_impacts.setdefault(item["param"], []).append(
                        {"dataset": key, "kind": item["kind"], "impact": item["impact"], "best": item["best_value"]}
                    )

                # 3) Successive Halving (auto_train method='halving')
                halv_res = busqueda.auto_train(
                    bundle,
                    eng,
                    n_trials=int(n_trials),
                    search_epochs=int(search_epochs),
                    final_epochs=int(final_epochs),
                    seed=int(seed),
                    train_seed=int(seed),
                    checkpoint_path=tmp_dir / f"{key}_s{seed}_halving.pt",
                    method="halving",
                    include_optimizer=include_optimizer,
                    include_grad_clip=include_grad_clip,
                    tune_batch_size=tune_batch_size,
                )
                halv_eval = metrics.evaluate_test(eng, halv_res.best_result.model, bundle)
                halv_comp, halv_m = _composite_and_metrics(bundle, halv_eval)
                halv_ep = int(halv_res.meta.get("total_epochs", 0))
                halv_sec = float(halv_res.meta.get("total_seconds", 0.0))
                print(f"  [halving] comp={halv_comp:.4f} ({_headline_str(bundle, halv_m)}) · {halv_ep} ep · {halv_sec:.1f}s", flush=True)

                rows.append(
                    {
                        "dataset": key,
                        "label": label,
                        "task": bundle.task,
                        "seed": int(seed),
                        "n_train": int(len(bundle.y_train)),
                        "scoring": strategy["scoring"],
                        "fixed": {
                            "composite": fixed_comp,
                            "metrics": fixed_m,
                            "headline": _headline_str(bundle, fixed_m),
                            "epochs": fixed_ep,
                            "seconds": fixed_sec,
                            "hparams": _format_hparams(base_fixed),
                        },
                        "random": {
                            "composite": rand_comp,
                            "metrics": rand_m,
                            "headline": _headline_str(bundle, rand_m),
                            "epochs": rand_ep,
                            "seconds": rand_sec,
                            "hparams": _format_hparams(rand_res.best.hparams),
                        },
                        "halving": {
                            "composite": halv_comp,
                            "metrics": halv_m,
                            "headline": _headline_str(bundle, halv_m),
                            "epochs": halv_ep,
                            "seconds": halv_sec,
                            "epochs_saved": int(halv_res.meta.get("epochs_saved", 0)),
                            "hparams": _format_hparams(halv_res.best.hparams),
                        },
                    }
                )

    summary = {
        method: {
            "mean_composite": round(statistics.mean(r[method]["composite"] for r in rows), 4) if rows else 0.0,
            "total_epochs": sum(r[method]["epochs"] for r in rows),
            "total_seconds": round(sum(r[method]["seconds"] for r in rows), 2),
        }
        for method in ("fixed", "random", "halving")
    }
    if summary["halving"]["total_seconds"] > 0:
        summary["speedup_halving_vs_random"] = round(
            summary["random"]["total_seconds"] / summary["halving"]["total_seconds"], 2
        )
    else:
        summary["speedup_halving_vs_random"] = 1.0

    sensitivity: list[dict[str, Any]] = []
    for param, entries in param_impacts.items():
        sensitivity.append(
            {
                "param": param,
                "kind": entries[0]["kind"],
                "mean_impact": round(statistics.mean(e["impact"] for e in entries), 4),
                "max_impact": round(max(e["impact"] for e in entries), 4),
                "datasets": len(entries),
                "details": entries,
            }
        )
    sensitivity.sort(key=lambda s: s["mean_impact"], reverse=True)

    payload = {
        "config": {
            "datasets": list(datasets),
            "seeds": [int(s) for s in seeds],
            "n_trials": int(n_trials),
            "search_epochs": int(search_epochs),
            "final_epochs": int(final_epochs),
            "include_optimizer": include_optimizer,
            "include_grad_clip": include_grad_clip,
        },
        "summary": summary,
        "sensitivity": sensitivity,
        "rows": rows,
    }
    (out_dir / "benchmark_automl.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    (out_dir / "benchmark_automl.md").write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    summary = payload["summary"]
    lines = [
        "# Benchmark AutoML: fixed vs random_search vs successive_halving",
        "",
        f"Config: `trials={cfg['n_trials']}`, `search_epochs={cfg['search_epochs']}`, "
        f"`final_epochs={cfg['final_epochs']}`, `seeds={cfg['seeds']}`.",
        "Clasificación compuesto = `0.4*acc + 0.3*f1_macro + 0.3*min_recall`. Regresión = `clip(R², 0, 1)`.",
        "",
        "## Comparación por dataset",
        "",
        "| Dataset | Método | Compuesto | Métricas en Test | Épocas totales | Segundos CPU | Ganador |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for r in payload["rows"]:
        for method in ("fixed", "random", "halving"):
            m = r[method]
            lines.append(
                f"| {r['dataset']} (s{r['seed']}) | `{method}` | {m['composite']:.4f} | {m['headline']} | "
                f"{m['epochs']} | {m['seconds']:.1f}s | `{m['hparams']}` |"
            )

    lines += [
        "",
        "## Resumen global (calidad vs cómputo)",
        "",
        "| Método | Compuesto medio | Épocas totales | Segundos CPU totales |",
        "|---|---:|---:|---:|",
    ]
    for method in ("fixed", "random", "halving"):
        s = summary[method]
        lines.append(f"| `{method}` | {s['mean_composite']:.4f} | {s['total_epochs']} | {s['total_seconds']:.1f}s |")
    lines.append("")
    lines.append(
        f"**Speedup `halving` vs `random`:** `{summary['speedup_halving_vs_random']}×` en tiempo CPU."
    )

    if payload["sensitivity"]:
        lines += [
            "",
            "## Sensibilidad de hiperparámetros en Validation (sobre random search)",
            "",
            "| Hiperparámetro | Tipo | Impacto medio | Impacto máx. |",
            "|---|---|---:|---:|",
        ]
        for s in payload["sensitivity"]:
            lines.append(f"| `{s['param']}` | {s['kind']} | {s['mean_impact']:.4f} | {s['max_impact']:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--datasets",
        default="wine,car,dropout,air",
        help=f"Lista separada por comas ({', '.join(CATALOG)})",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--search-epochs", type=int, default=18)
    parser.add_argument("--final-epochs", type=int, default=45)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "resultados")
    parser.add_argument("--tune-batch", action="store_true", help="Explorar también batch_size además del fijo por tamaño")
    args = parser.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    run(
        datasets,
        seeds=args.seeds,
        n_trials=args.trials,
        search_epochs=args.search_epochs,
        final_epochs=args.final_epochs,
        out_dir=args.out_dir,
        tune_batch_size=args.tune_batch,
    )


if __name__ == "__main__":
    main()
