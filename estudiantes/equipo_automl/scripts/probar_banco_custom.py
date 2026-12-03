"""Banco de tres datasets custom (Adult, Car, Student Dropout).

Entrena el motor, mide test una vez, y vuelca errores concretos
(matriz, pares peor confundidos, colapso a clase mayoritaria).

    python3 scripts/probar_banco_custom.py
    python3 scripts/probar_banco_custom.py --only car

Decisiones antes de medir (Explain the Number):
  * Éxito: accuracy de test ≥ mayoría + 5 pp, y train_loss baja.
  * Falla fuerte: predice casi solo la clase mayoritaria (recall minoría ≈ 0).
  * Ruido: una semilla (42); no interpretar deltas < 1 pp.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
import trainer_engine as engine  # noqa: E402

SPECS: dict[str, dict] = {
    "adult": {
        "csv": ROOT / "datasets/adult/adult.csv",
        "target": "income",
        "task": "classification",
        "epochs": 25,
        "batch_size": 128,
        "hidden_layers": (64, 32),
        "lr": 1e-3,
        "notes": "UCI Adult; imbalance ~76% <=50K",
    },
    "car": {
        "csv": ROOT / "datasets/car_evaluation/car.csv",
        "target": "class",
        "task": "classification",
        "epochs": 60,
        "batch_size": 64,
        "hidden_layers": (64, 32),
        "lr": 1e-3,
        "notes": "UCI Car Evaluation; ~70% unacc, minority good/vgood",
    },
    "dropout": {
        "csv": ROOT / "datasets/student_dropout/data.csv",
        "target": "Target",
        "task": "classification",
        "epochs": 40,
        "batch_size": 64,
        "hidden_layers": (64, 32),
        "lr": 1e-3,
        "notes": "Predict students dropout; Graduate/Dropout/Enrolled",
    },
}


def _majority_baseline(y: np.ndarray) -> tuple[str, float]:
    vals, counts = np.unique(y.astype(str), return_counts=True)
    i = int(counts.argmax())
    return str(vals[i]), float(counts[i] / counts.sum())


def _top_confusions(cm: np.ndarray, names: list[str], k: int = 5) -> list[dict]:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            n = int(cm[i, j])
            if n:
                pairs.append({"real": names[i], "pred": names[j], "n": n})
    pairs.sort(key=lambda p: p["n"], reverse=True)
    return pairs[:k]


def _collapse_score(cm: np.ndarray) -> dict:
    """Fraction of predictions that land on the single most-predicted class."""
    pred_counts = cm.sum(axis=0)
    total = int(pred_counts.sum())
    if total == 0:
        return {"majority_pred_class_idx": None, "pred_mass": 0.0}
    idx = int(pred_counts.argmax())
    return {"majority_pred_class_idx": idx, "pred_mass": float(pred_counts[idx] / total)}


def run_one(name: str, spec: dict) -> dict:
    t0 = time.perf_counter()
    csv_path = Path(spec["csv"])
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    df = dm.read_csv(csv_path)
    if spec["target"] not in df.columns:
        raise SystemExit(f"{name}: missing target {spec['target']!r} in {list(df.columns)}")
    bundle = dm.prepare_tabular(
        df,
        target=spec["target"],
        task=spec["task"],
        seed=42,
        scaling="standard",
    )
    sizes = {k: int(v) for k, v in bundle.split.sizes().items()}

    # Baseline on raw target before encoding, using train labels distribution of test
    # Majority from full y before split is fine for "null model" reference; use test labels.
    y_test_names = [bundle.class_names[int(i)] for i in np.asarray(bundle.y_test).ravel()]
    maj_label, maj_rate = _majority_baseline(np.asarray(y_test_names))

    ckpt = ROOT / "checkpoints" / f"banco_{name}.pt"
    history_brief = []

    def on_epoch(rec):
        if rec.epoch == 1 or rec.is_best or rec.epoch % 10 == 0:
            history_brief.append(
                {
                    "epoch": rec.epoch,
                    "train_loss": float(rec.train_loss),
                    "val_loss": float(rec.val_loss),
                    "val_metric": float(rec.val_metric),
                    "is_best": bool(rec.is_best),
                }
            )

    result = engine.train(
        bundle,
        engine.TrainConfig(
            learning_rate=spec["lr"],
            batch_size=spec["batch_size"],
            epochs=spec["epochs"],
            optimizer="adam",
            weight_decay=1e-4,
            hidden_layers=tuple(spec["hidden_layers"]),
            dropout=0.1,
            patience=max(6, spec["epochs"] // 5),
            min_delta=1e-4,
            seed=42,
            device="cpu",
            checkpoint_path=ckpt,
        ),
        on_epoch_end=on_epoch,
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    names = list(bundle.class_names)
    cm = np.asarray(test["confusion_matrix"])
    per_class = test["per_class"].to_dict(orient="records")
    collapse = _collapse_score(cm)
    collapse["majority_pred_class"] = (
        names[collapse["majority_pred_class_idx"]] if collapse["majority_pred_class_idx"] is not None else None
    )

    first = result.history[0]
    last = result.history[-1]
    train_dropped = float(first.train_loss - last.train_loss)
    acc = float(test["accuracy"])
    gap_pp = (acc - maj_rate) * 100.0

    out = {
        "name": name,
        "notes": spec["notes"],
        "csv": str(csv_path.relative_to(ROOT)),
        "task": bundle.task,
        "n_features": int(np.prod(bundle.input_shape)),
        "n_outputs": int(bundle.n_outputs),
        "class_names": names,
        "sizes": sizes,
        "majority_test_label": maj_label,
        "majority_test_rate": maj_rate,
        "best_epoch": int(result.best_epoch),
        "best_val_loss": float(result.best_val_loss),
        "stopped_early": bool(result.stopped_early),
        "epochs_ran": len(result.history),
        "train_loss_first": float(first.train_loss),
        "train_loss_last": float(last.train_loss),
        "train_loss_drop": train_dropped,
        "test_accuracy": acc,
        "test_f1_macro": float(test["f1_macro"]),
        "test_recall_macro": float(test["recall_macro"]),
        "gap_vs_majority_pp": gap_pp,
        "collapse": collapse,
        "per_class": per_class,
        "top_confusions": _top_confusions(cm, names),
        "confusion_matrix": cm.tolist(),
        "history_brief": history_brief,
        "seconds": round(time.perf_counter() - t0, 2),
        "flags": [],
    }
    if gap_pp < 5.0:
        out["flags"].append("weak_vs_majority")
    if collapse["pred_mass"] >= 0.90:
        out["flags"].append("prediction_collapse")
    if train_dropped <= 0.01:
        out["flags"].append("train_loss_flat")
    # minority recall
    for row in per_class:
        if row["soporte"] > 0 and row["recall"] < 0.15 and row["clase"] != maj_label:
            out["flags"].append(f"low_recall:{row['clase']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(SPECS), help="correr un solo dataset")
    args = parser.parse_args()
    names = [args.only] if args.only else list(SPECS)

    results = []
    for name in names:
        print(f"\n===== {name} =====")
        r = run_one(name, SPECS[name])
        results.append(r)
        print(
            f"acc={r['test_accuracy']:.3f} majority={r['majority_test_rate']:.3f} "
            f"gap={r['gap_vs_majority_pp']:+.1f}pp f1_macro={r['test_f1_macro']:.3f} "
            f"collapse={r['collapse']['pred_mass']:.2f}->{r['collapse']['majority_pred_class']} "
            f"flags={r['flags']}  ({r['seconds']}s)"
        )
        for c in r["top_confusions"][:3]:
            print(f"  confuse {c['real']}→{c['pred']}: {c['n']}")

    out_dir = ROOT / "resultados"
    out_dir.mkdir(exist_ok=True)
    payload = {
        "decision_rule": {
            "success": "test acc ≥ majority + 5pp and train_loss drops",
            "strong_fail": "prediction_collapse (≥90% preds on one class) or minority recall < 0.15",
            "noise_floor_pp": 1.0,
            "seed": 42,
            "runs_per_dataset": 1,
        },
        "runs": results,
    }
    (out_dir / "banco_custom.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# Banco custom — Adult / Car / Dropout",
        "",
        "Regla: éxito si accuracy ≥ mayoría + 5 pp y la train_loss baja. "
        "Falla fuerte si ≥90% de predicciones caen en una sola clase.",
        "",
        "| dataset | features | majority | acc | gap pp | F1 macro | collapse | flags | s |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['name']}` | {r['n_features']} | {r['majority_test_rate']:.3f} ({r['majority_test_label']}) | "
            f"{r['test_accuracy']:.3f} | {r['gap_vs_majority_pp']:+.1f} | {r['test_f1_macro']:.3f} | "
            f"{r['collapse']['pred_mass']:.2f}→{r['collapse']['majority_pred_class']} | "
            f"{','.join(r['flags']) or '—'} | {r['seconds']} |"
        )
    lines.append("")
    lines.append("## Peores confusiones")
    lines.append("")
    for r in results:
        lines.append(f"### {r['name']}")
        lines.append("")
        for c in r["top_confusions"]:
            lines.append(f"- {c['real']} → {c['pred']}: {c['n']}")
        lines.append("")
        lines.append("Por clase (test):")
        lines.append("")
        lines.append("| clase | precision | recall | f1 | soporte |")
        lines.append("|---|---:|---:|---:|---:|")
        for row in r["per_class"]:
            lines.append(
                f"| {row['clase']} | {row['precision']:.3f} | {row['recall']:.3f} | "
                f"{row['f1']:.3f} | {row['soporte']} |"
            )
        lines.append("")
    (out_dir / "banco_custom.md").write_text("\n".join(lines))
    print(f"\nWrote {out_dir / 'banco_custom.md'}")


if __name__ == "__main__":
    main()
