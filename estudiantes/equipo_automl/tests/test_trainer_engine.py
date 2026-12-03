"""El motor real baja la pérdida y cumple el contrato de la UI."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import data_manager as dm
import trainer_engine as engine


def _train(bundle, **kwargs):
    folder = tempfile.mkdtemp()
    config = engine.TrainConfig(
        checkpoint_path=Path(folder) / "best_model.pt",
        device="cpu",
        **kwargs,
    )
    return engine.train(bundle, config)


def test_iris_loss_drops_and_checkpoint_reloads():
    bundle = dm.load_builtin("Iris", seed=0)
    result = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=25,
        hidden_layers=(16,),
        dropout=0.0,
        patience=25,
        seed=0,
    )
    assert result.history[-1].train_loss < result.history[0].train_loss * 0.6
    assert result.history[-1].val_metric > 0.7
    assert result.checkpoint_path.is_file()
    assert result.best_epoch >= 1

    sample = bundle.X_test[:8]
    with torch.inference_mode():
        current = result.model(torch.as_tensor(sample))
    reloaded, blob = engine.load_checkpoint(result.checkpoint_path)
    with torch.inference_mode():
        again = reloaded(torch.as_tensor(sample))
    assert torch.allclose(current.cpu(), again, atol=1e-5)
    assert blob["best_epoch"] == result.best_epoch
    assert blob["model_config"]["kind"] == "tabular"
    assert "preprocessor" in blob and blob["preprocessor"]["type"] == "tabular"

    probabilities = engine.predict(result.model, bundle.X_test, "classification")
    assert probabilities.shape == (len(bundle.y_test), bundle.n_outputs)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)


def test_wine_regression_reports_standardized_rmse():
    bundle = dm.load_builtin("Wine Quality (tinto)", seed=1)
    result = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=64,
        epochs=12,
        hidden_layers=(32,),
        dropout=0.0,
        patience=12,
        seed=1,
    )
    assert result.history[-1].train_loss < result.history[0].train_loss * 0.85
    assert min(h.val_metric for h in result.history) < result.history[0].val_metric
    predicted = engine.predict(result.model, bundle.X_val, "regression")
    assert predicted.shape == bundle.y_val.shape


def test_early_stopping_cuts_the_run():
    bundle = dm.load_builtin("Iris", seed=2)
    result = _train(
        bundle,
        learning_rate=1e-2,
        batch_size=16,
        epochs=30,
        hidden_layers=(8,),
        dropout=0.0,
        patience=2,
        min_delta=1e6,
        seed=2,
    )
    assert result.stopped_early
    assert len(result.history) == 3
    assert result.best_epoch == 1
    assert [record.is_best for record in result.history] == [True, False, False]


def test_should_stop_halts_after_the_current_epoch():
    bundle = dm.load_builtin("Iris", seed=3)
    seen = {"n": 0}

    def stop() -> bool:
        return seen["n"] >= 1

    def count(record) -> None:
        seen["n"] += 1

    folder = tempfile.mkdtemp()
    result = engine.train(
        bundle,
        engine.TrainConfig(
            epochs=10,
            learning_rate=1e-2,
            batch_size=16,
            hidden_layers=(8,),
            dropout=0.0,
            patience=10,
            checkpoint_path=Path(folder) / "best_model.pt",
            device="cpu",
            seed=3,
        ),
        on_epoch_end=count,
        should_stop=stop,
    )
    assert len(result.history) == 1
    assert result.stopped_early
    assert seen["n"] == 1


def test_image_cnn_trains_on_a_synthetic_batch():
    rng = np.random.default_rng(4)
    images = rng.normal(size=(24, 1, 8, 8)).astype(np.float32)
    labels = rng.integers(0, 3, size=24).astype(np.int64)

    class _Preprocessor:
        def state_dict(self):
            return {"type": "image"}

    class _Bundle:
        kind = "image"
        task = "classification"
        preprocessor = _Preprocessor()

        @property
        def input_shape(self):
            return (1, 8, 8)

        @property
        def n_outputs(self):
            return 3

        def dataloaders(self, batch_size, seed=None):
            generator = torch.Generator().manual_seed(0 if seed is None else seed)
            dataset = TensorDataset(torch.from_numpy(images), torch.from_numpy(labels))
            train = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
            holdout = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            return {"train": train, "val": holdout, "test": holdout}

    result = _train(
        _Bundle(),
        learning_rate=1e-2,
        batch_size=8,
        epochs=2,
        hidden_layers=(16,),
        dropout=0.1,
        patience=2,
        seed=4,
    )
    assert len(result.history) == 2
    assert np.isfinite(result.history[-1].train_loss)
    probabilities = engine.predict(result.model, images, "classification", batch_size=5)
    assert probabilities.shape == (24, 3)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    reloaded, blob = engine.load_checkpoint(result.checkpoint_path)
    assert blob["model_config"]["kind"] == "image"
    assert blob["preprocessor"]["type"] == "image"
    with torch.inference_mode():
        left = result.model(torch.from_numpy(images[:4]))
        right = reloaded(torch.from_numpy(images[:4]))
    assert torch.allclose(left.cpu(), right, atol=1e-5)


def test_class_weights_raises_minority_recall_vs_none():
    """CE con class_weights=True debe ayudar a la minoría en un tabular 90/10 sintético."""
    rng = np.random.default_rng(7)
    n_maj, n_min = 180, 20
    x_maj = rng.normal(loc=0.0, scale=1.0, size=(n_maj, 4)).astype(np.float32)
    x_min = rng.normal(loc=2.5, scale=1.0, size=(n_min, 4)).astype(np.float32)
    X = np.vstack([x_maj, x_min])
    y = np.array([0] * n_maj + [1] * n_min, dtype=np.int64)
    order = rng.permutation(len(y))
    X, y = X[order], y[order]

    class _Preprocessor:
        def state_dict(self):
            return {"type": "tabular"}

    class _Bundle:
        kind = "tabular"
        task = "classification"
        class_names = ("maj", "min")
        preprocessor = _Preprocessor()
        n_outputs = 2
        input_shape = (4,)
        X_train = X[:140]
        y_train = y[:140]
        X_test = X[160:]
        y_test = y[160:]

        @property
        def class_weights(self):
            counts = np.bincount(self.y_train, minlength=self.n_outputs).astype(float)
            weights = np.where(
                counts > 0,
                len(self.y_train) / (self.n_outputs * np.maximum(counts, 1)),
                0.0,
            )
            return weights.astype(np.float32)

        def arrays(self, split: str):
            if split == "train":
                return X[:140], y[:140]
            if split == "val":
                return X[140:160], y[140:160]
            return X[160:], y[160:]

        def dataloaders(self, batch_size, seed=None):
            generator = torch.Generator().manual_seed(0 if seed is None else seed)
            parts = {}
            for name, sl in (("train", slice(0, 140)), ("val", slice(140, 160)), ("test", slice(160, None))):
                ds = TensorDataset(torch.from_numpy(X[sl]), torch.from_numpy(y[sl]))
                parts[name] = DataLoader(
                    ds,
                    batch_size=batch_size,
                    shuffle=(name == "train"),
                    generator=generator if name == "train" else None,
                )
            return parts

    bundle = _Bundle()
    common = dict(
        learning_rate=5e-2,
        batch_size=32,
        epochs=40,
        hidden_layers=(16,),
        dropout=0.0,
        patience=40,
        seed=7,
    )
    none_result = _train(bundle, class_weights=False, **common)
    bal_result = _train(bundle, class_weights=True, **common)

    def minority_recall(result) -> float:
        proba = engine.predict(result.model, bundle.X_test, "classification")
        pred = proba.argmax(axis=1)
        mask = bundle.y_test == 1
        if not mask.any():
            return 0.0
        return float((pred[mask] == 1).mean())

    assert minority_recall(bal_result) >= minority_recall(none_result) - 1e-9
    assert minority_recall(bal_result) >= 0.3
    _, blob = engine.load_checkpoint(bal_result.checkpoint_path)
    assert blob["train_config"]["class_weights"] is True

