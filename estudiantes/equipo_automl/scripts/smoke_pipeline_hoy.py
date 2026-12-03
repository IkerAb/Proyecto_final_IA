"""Smoke E2E de la pipeline (intake → prepare → train → eval → infer → busqueda)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("INTAKE_LLM_PROVIDER", "mock")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import busqueda
import data_manager as dm
import metrics
import trainer_engine as eng
from intake import run_intake


def main() -> int:
    iris = ROOT / "datasets" / "iris.csv"
    assert iris.exists(), f"missing {iris}"

    # 1) intake on native CSV
    result = run_intake(str(iris))
    assert result.status in {"passthrough", "needs_answer", "translated", "rejected"}
    assert result.status != "rejected", result.reason
    # Iris should not block; if it does, answer confirm_edits=ninguna once.
    if result.status == "needs_answer":
        result = run_intake(str(iris), answers={"confirm_edits": "ninguna"})
    resolved = result.resolved_path()
    assert resolved is not None, f"no resolved path for status={result.status}"
    print(f"intake: status={result.status} path={resolved.name} warnings={len(result.warnings)}")

    # 2) prepare (same path as app after intake)
    df = dm.read_csv(resolved)
    bundle = dm.prepare_tabular(
        df,
        target="species",
        task="classification",
        exclude_columns=[],
        seed=42,
    )
    print(f"prepare: task={bundle.task} n_train={len(bundle.X_train)} n_test={len(bundle.X_test)}")

    # 3) train short
    ckpt = Path(tempfile.mkdtemp()) / "smoke.pt"
    config = eng.TrainConfig(
        hidden_layers=(32,),
        epochs=3,
        batch_size=16,
        learning_rate=1e-2,
        patience=2,
        checkpoint_path=ckpt,
        class_weights=True,
        device="cpu",
    )
    train_result = eng.train(bundle, config)
    assert train_result.model is not None
    print(f"train: epochs={len(train_result.history)} best_val={train_result.best_val_loss:.4f}")

    # 4) eval
    eval_out = metrics.evaluate_test(eng, train_result.model, bundle)
    print(f"eval: accuracy={eval_out.get('accuracy')} f1={eval_out.get('f1_macro')}")

    # 5) infer on a few test rows
    proba = eng.predict(train_result.model, bundle.X_test[:5], "classification")
    assert proba.shape == (5, bundle.n_outputs)
    assert abs(float(proba.sum(axis=1).mean()) - 1.0) < 1e-4
    print(f"infer: sample_preds={proba.argmax(axis=1).tolist()}")

    # 6) busqueda 2 trials
    base = {
        "epochs": 2,
        "hidden_layers": (16,),
        "batch_size": 32,
        "learning_rate": 1e-2,
        "patience": 2,
        "dropout": 0.0,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "seed": 0,
        "device": "cpu",
        "class_weights": False,
    }
    search = busqueda.random_search(
        bundle=bundle,
        engine=eng,
        base_hparams=base,
        n_trials=2,
        seed=0,
    )
    print(f"busqueda: trials={len(search.trials)} best_val={search.best.best_val_loss if search.best else None}")
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
