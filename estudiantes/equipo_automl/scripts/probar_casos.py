"""Banco de probes del motor: señal, sin señal y bordes del pipeline.

    python3 scripts/probar_casos.py
    python3 scripts/probar_casos.py --out resultados/probes.md

Sale con código 1 si un caso que debía pasar falla.
No usa Gradio. No toca el test para elegir hiperparámetros.
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
import metrics  # noqa: E402
import trainer_engine as engine  # noqa: E402

OUT_DEFAULT = ROOT / "resultados" / "probes.md"


@dataclasses.dataclass
class CaseResult:
    name: str
    ok: bool
    detail: str
    seconds: float


def _ckpt(name: str) -> Path:
    folder = Path(tempfile.mkdtemp(prefix=f"probe_{name}_"))
    return folder / "best.pt"


def _train(bundle, **kwargs):
    path = kwargs.pop("checkpoint_path", None) or _ckpt("run")
    config = engine.TrainConfig(checkpoint_path=path, device="cpu", **kwargs)
    return engine.train(bundle, config), path


def case_iris_signal() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=0)
    result, path = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=12,
        hidden_layers=(16,),
        dropout=0.0,
        patience=12,
        seed=0,
        checkpoint_path=_ckpt("iris"),
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    first, last = result.history[0], result.history[-1]
    ok = last.train_loss < first.train_loss * 0.6 and test["accuracy"] >= 0.8
    detail = (
        f"train {first.train_loss:.4f}→{last.train_loss:.4f}; "
        f"test acc={test['accuracy']:.3f} F1={test['f1_macro']:.3f}; "
        f"mejor época {result.best_epoch}"
    )
    return CaseResult("Iris (señal)", ok, detail, time.perf_counter() - t0)


def case_wine_regression() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Wine Quality (tinto)", seed=1)
    result, _ = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=64,
        epochs=8,
        hidden_layers=(32,),
        dropout=0.0,
        patience=8,
        seed=1,
        checkpoint_path=_ckpt("wine"),
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    first, last = result.history[0], result.history[-1]
    ok = last.train_loss < first.train_loss * 0.9 and test["rmse"] < 1.2
    detail = (
        f"train {first.train_loss:.4f}→{last.train_loss:.4f}; "
        f"test MAE={test['mae']:.3f} RMSE={test['rmse']:.3f} R²={test['r2']:.3f}"
    )
    return CaseResult("Wine (regresión)", ok, detail, time.perf_counter() - t0)


def case_mnist_cnn() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("MNIST (2000 imágenes)", seed=0)
    result, _ = _train(
        bundle,
        learning_rate=1e-3,
        batch_size=64,
        epochs=3,
        hidden_layers=(64,),
        dropout=0.0,
        patience=3,
        seed=0,
        checkpoint_path=_ckpt("mnist"),
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    finite = all(np.isfinite(h.train_loss) and np.isfinite(h.val_loss) for h in result.history)
    # Con 3 épocas no pedimos SOTA: pedimos que el cableado CNN corra y no sea azar puro.
    chance = 1.0 / bundle.n_outputs
    ok = finite and len(result.history) == 3 and test["accuracy"] > chance
    detail = (
        f"épocas={len(result.history)}; "
        f"train {result.history[0].train_loss:.4f}→{result.history[-1].train_loss:.4f}; "
        f"test acc={test['accuracy']:.3f} (azar≈{chance:.2f})"
    )
    return CaseResult("MNIST CNN (3 épocas)", ok, detail, time.perf_counter() - t0)


def case_shuffled_labels() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=0)
    rng = np.random.default_rng(99)
    # Misma X, etiquetas rotas: no hay señal que aprender.
    bundle.y_train = rng.permutation(bundle.y_train)
    bundle.y_val = rng.permutation(bundle.y_val)
    bundle.y_test = rng.permutation(bundle.y_test)
    result, _ = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=12,
        hidden_layers=(16,),
        dropout=0.0,
        patience=12,
        seed=0,
        checkpoint_path=_ckpt("shuffle"),
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    # Con etiquetas rotas el test no debería verse “resuelto”.
    ok = test["accuracy"] < 0.6
    detail = (
        f"test acc={test['accuracy']:.3f} (umbral <0.60); "
        f"train {result.history[0].train_loss:.4f}→{result.history[-1].train_loss:.4f}"
    )
    return CaseResult("Iris etiquetas barajadas", ok, detail, time.perf_counter() - t0)


def case_early_stopping() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=2)
    result, _ = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=30,
        hidden_layers=(8,),
        dropout=0.0,
        patience=2,
        min_delta=1e6,
        seed=2,
        checkpoint_path=_ckpt("early"),
    )
    ok = (
        result.stopped_early
        and len(result.history) == 3
        and result.best_epoch == 1
        and [h.is_best for h in result.history] == [True, False, False]
    )
    detail = (
        f"épocas={len(result.history)}; best={result.best_epoch}; "
        f"stopped_early={result.stopped_early}; "
        f"is_best={[h.is_best for h in result.history]}"
    )
    return CaseResult("Early stopping", ok, detail, time.perf_counter() - t0)


def case_should_stop() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=3)
    seen = {"n": 0}

    def stop() -> bool:
        return seen["n"] >= 1

    def count(_record) -> None:
        seen["n"] += 1

    result = engine.train(
        bundle,
        engine.TrainConfig(
            epochs=10,
            learning_rate=1e-2,
            batch_size=16,
            hidden_layers=(8,),
            dropout=0.0,
            patience=10,
            seed=3,
            checkpoint_path=_ckpt("stop"),
            device="cpu",
        ),
        on_epoch_end=count,
        should_stop=stop,
    )
    ok = len(result.history) == 1 and result.stopped_early and seen["n"] == 1
    detail = f"épocas={len(result.history)}; callbacks={seen['n']}; stopped_early={result.stopped_early}"
    return CaseResult("should_stop", ok, detail, time.perf_counter() - t0)


def case_single_class_folder() -> CaseResult:
    t0 = time.perf_counter()
    folder = Path(tempfile.mkdtemp(prefix="probe_oneclass_"))
    try:
        only = folder / "solo"
        only.mkdir()
        for i in range(4):
            Image.fromarray(np.full((16, 16), 40 + i * 10, dtype=np.uint8)).save(only / f"{i}.png")
        try:
            dm.prepare_images(folder, image_size=16, seed=0)
            ok = False
            detail = "prepare_images no falló con una sola clase"
        except ValueError as exc:
            # Con una sola carpeta, _image_root baja a ella y luego no hay subcarpetas
            # de clase: el error típico es "No encontré imágenes…", no el de "≥2 clases".
            msg = str(exc)
            ok = "imagen" in msg.lower() or "clase" in msg.lower()
            detail = f"ValueError (bloquea el train): {msg}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return CaseResult("Una sola clase (error)", ok, detail, time.perf_counter() - t0)


def case_empty_hidden_layers() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=0)
    result, path = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=10,
        hidden_layers=(),
        dropout=0.0,
        patience=10,
        seed=0,
        checkpoint_path=_ckpt("linear"),
    )
    test = metrics.evaluate_test(engine, result.model, bundle)
    ok = (
        result.history[-1].train_loss < result.history[0].train_loss
        and test["accuracy"] >= 0.7
        and path.is_file()
    )
    detail = (
        f"head lineal; train {result.history[0].train_loss:.4f}→{result.history[-1].train_loss:.4f}; "
        f"test acc={test['accuracy']:.3f}"
    )
    return CaseResult("hidden_layers=()", ok, detail, time.perf_counter() - t0)


def case_checkpoint_reload() -> CaseResult:
    t0 = time.perf_counter()
    bundle = dm.load_builtin("Iris", seed=0)
    path = _ckpt("reload")
    result, _ = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=8,
        hidden_layers=(16,),
        dropout=0.0,
        patience=8,
        seed=0,
        checkpoint_path=path,
    )
    reloaded, blob = engine.load_checkpoint(path)
    sample = torch.as_tensor(np.asarray(bundle.X_test[:6]), dtype=torch.float32)
    with torch.inference_mode():
        left = result.model(sample)
        right = reloaded(sample)
    match = torch.allclose(left.cpu(), right, atol=1e-5)
    ok = match and blob["best_epoch"] == result.best_epoch and "preprocessor" in blob
    detail = (
        f"allclose={bool(match)}; best_epoch blob={blob.get('best_epoch')} "
        f"result={result.best_epoch}; preproc={blob.get('preprocessor', {}).get('type')}"
    )
    return CaseResult("Checkpoint reload", ok, detail, time.perf_counter() - t0)


CASES = [
    case_iris_signal,
    case_wine_regression,
    case_mnist_cnn,
    case_shuffled_labels,
    case_early_stopping,
    case_should_stop,
    case_single_class_folder,
    case_empty_hidden_layers,
    case_checkpoint_reload,
]


def _table(rows: list[CaseResult]) -> str:
    lines = [
        "| Caso | Resultado | Detalle | Segundos |",
        "|---|---|---|---|",
    ]
    for row in rows:
        mark = "PASS" if row.ok else "FAIL"
        detail = row.detail.replace("|", "/")
        lines.append(f"| {row.name} | {mark} | {detail} | {row.seconds:.2f} |")
    return "\n".join(lines)


def write_report(path: Path, rows: list[CaseResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for r in rows if r.ok)
    body = f"""# Probes del motor

Corridos con `python3 scripts/probar_casos.py`.
Sin Gradio. El test solo se evalúa al final de cada caso con señal; no elige hiperparámetros.

**Resumen:** {passed}/{len(rows)} PASS.

{_table(rows)}

## Lectura

- Iris y `hidden_layers=()` muestran que, con señal, la pérdida baja y el test queda lejos del azar.
- Wine confirma el camino de regresión (métricas en escala original vía `inverse_target`).
- MNIST (pocas épocas) solo exige que la CNN corra y beat al azar 1/10.
- Etiquetas barajadas: misma red, sin señal útil; el accuracy de test no se “resuelve”.
- Early stopping / `should_stop` / una sola clase / checkpoint cubren los bordes del contrato.
"""
    path.write_text(body, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    rows: list[CaseResult] = []
    print(f"{'caso':<28} {'ok':<5} detalle")
    for fn in CASES:
        try:
            row = fn()
        except Exception as exc:  # noqa: BLE001 — el probe debe reportar el fallo
            row = CaseResult(fn.__name__, False, f"EXC {type(exc).__name__}: {exc}", 0.0)
            traceback.print_exc()
        rows.append(row)
        print(f"{row.name:<28} {'PASS' if row.ok else 'FAIL':<5} {row.detail}")

    write_report(args.out, rows)
    print(f"\nInforme: {args.out}")
    return 0 if all(r.ok for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
