"""Pruebas del Data Manager (Integrante 1): parser, limpieza, encoding, partición y leakage."""

import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import data_manager as dm


# ----------------------------------------------------------------- partición


def test_split_sizes_cover_everything_and_are_disjoint():
    s = dm.split_indices(1000, seed=0)
    assert s.sizes() == {"train": 800, "val": 100, "test": 100}
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert sorted(all_idx.tolist()) == list(range(1000))


def test_split_is_reproducible_and_depends_on_seed():
    a, b, c = dm.split_indices(200, seed=1), dm.split_indices(200, seed=1), dm.split_indices(200, seed=2)
    assert np.array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)


def test_stratified_split_keeps_class_proportions():
    labels = np.array(["a"] * 500 + ["b"] * 300 + ["c"] * 200)
    s = dm.split_indices(len(labels), seed=0, stratify=labels)
    for part in (s.train, s.val, s.test):
        props = pd.Series(labels[part]).value_counts(normalize=True)
        assert props["a"] == pytest.approx(0.5, abs=0.02)
        assert props["c"] == pytest.approx(0.2, abs=0.02)


def test_rare_class_always_lands_in_train():
    labels = np.array(["a"] * 50 + ["rara"])
    s = dm.split_indices(len(labels), seed=0, stratify=labels)
    assert 50 in s.train


def test_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        dm.split_indices(100, ratios=(0.5, 0.5, 0.5))


# ----------------------------------------------------------------- parser


def test_read_csv_detects_semicolon_and_null_tokens(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a;b;c\n1;?;x\n2;3;NA\n4;5;y\n")
    df = dm.read_csv(p)
    assert list(df.columns) == ["a", "b", "c"]
    assert df["b"].isna().sum() == 1 and df["c"].isna().sum() == 1


def test_read_builtin_wine_uses_semicolons():
    df = dm.read_csv(dm.BUILTIN_DATASETS["Wine Quality (tinto)"]["path"])
    assert df.shape == (1599, 12)


def test_infer_task():
    assert dm.infer_task(pd.Series(["a", "b"])) == "classification"
    assert dm.infer_task(pd.Series([3, 5, 6, 5, 7])) == "classification"
    assert dm.infer_task(pd.Series(np.linspace(0, 1, 50))) == "regression"


# ----------------------------------------------------------------- leakage


def _toy_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "num": rng.normal(10, 2, n),
            "color": rng.choice(["rojo", "verde", "azul"], n),
            "id": [f"id{i}" for i in range(n)],
            "constante": 1,
            "y": rng.choice(["si", "no"], n),
        }
    )


def test_statistics_are_fitted_only_on_train():
    df = _toy_frame()
    b = dm.prepare_tabular(df, "y", seed=0)
    train_rows = df.iloc[b.split.train]
    assert b.preprocessor.center_["num"] == pytest.approx(train_rows["num"].mean())
    assert b.preprocessor.scale_["num"] == pytest.approx(train_rows["num"].std(ddof=0))
    assert b.X_train[:, 0].mean() == pytest.approx(0, abs=1e-5)
    assert b.report["leakage"]["estadisticos_ajustados_solo_con_train"]


def test_changing_test_rows_does_not_change_the_preprocessor():
    df = _toy_frame()
    b1 = dm.prepare_tabular(df, "y", seed=0)
    tampered = df.copy()
    tampered.loc[b1.split.test, "num"] = 1e6  # valores absurdos solo en Test
    b2 = dm.prepare_tabular(tampered, "y", seed=0)
    assert np.array_equal(b1.split.test, b2.split.test)
    assert b1.preprocessor.center_ == b2.preprocessor.center_
    assert np.allclose(b1.X_train, b2.X_train)


def test_imputation_uses_train_median_and_mode():
    df = _toy_frame()
    df.loc[::7, "num"] = np.nan
    df.loc[::5, "color"] = None
    b = dm.prepare_tabular(df, "y", seed=0)
    train_rows = df.iloc[b.split.train]
    assert b.preprocessor.impute_values_["num"] == pytest.approx(train_rows["num"].median())
    assert b.preprocessor.impute_values_["color"] == train_rows["color"].mode().iloc[0]
    assert not np.isnan(b.X_train).any() and not np.isnan(b.X_test).any()


def test_cleaning_drops_id_constant_and_null_target_and_duplicates():
    df = _toy_frame()
    df.loc[0, "y"] = None
    df = pd.concat([df, df.iloc[[5]]])  # duplicado exacto
    b = dm.prepare_tabular(df, "y", seed=0)
    dropped = b.preprocessor.dropped_cols_
    assert "id" in dropped and "constante" in dropped
    assert b.report["limpieza"]["sin_objetivo_eliminadas"] == 1
    assert b.report["limpieza"]["duplicados_eliminados"] == 1
    assert b.feature_names == ["num", "color=azul", "color=rojo", "color=verde"]


def test_unseen_category_becomes_zero_vector():
    df = _toy_frame()
    b = dm.prepare_tabular(df, "y", seed=0)
    row = df.iloc[[0]].copy()
    row["color"] = "morado"
    x = b.preprocessor.transform(row)
    assert x[0, 1:].tolist() == [0.0, 0.0, 0.0]


def test_high_cardinality_uses_ordinal_and_explicit_order_is_respected():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "ciudad": rng.choice([f"c{i}" for i in range(30)], 300),
            "talla": rng.choice(["S", "M", "L"], 300),
            "y": rng.normal(size=300),
        }
    )
    b = dm.prepare_tabular(df, "y", ordinal_orders={"talla": ["S", "M", "L"]}, scaling="none")
    assert "ciudad" in b.preprocessor.ordinal_cols_
    assert b.preprocessor.ordinal_cols_["talla"] == ["S", "M", "L"]
    x = b.preprocessor.transform(pd.DataFrame({"ciudad": ["c0"], "talla": ["L"]}))
    assert x[0, b.feature_names.index("talla")] == 2.0


def test_regression_target_is_standardized_with_train_and_invertible():
    df = _toy_frame().assign(y=np.arange(200, dtype=float))
    b = dm.prepare_tabular(df, "y", task="regression", seed=0)
    assert b.y_train.shape == (len(b.split.train), 1)
    assert b.y_train.mean() == pytest.approx(0, abs=1e-5)
    restored = b.inverse_target(b.y_test).ravel()
    assert np.allclose(restored, df["y"].iloc[b.split.test].to_numpy(), atol=1e-3)


def test_state_dict_roundtrip():
    df = _toy_frame()
    b = dm.prepare_tabular(df, "y", seed=0)
    clone = dm.preprocessor_from_state_dict(b.preprocessor.state_dict())
    assert np.allclose(clone.transform(df.iloc[b.split.test]), b.X_test)


# ----------------------------------------------------------------- imágenes


def _make_image_zip(tmp_path, per_class=10):
    root = tmp_path / "imgs" / "envoltorio"
    for c, value in (("gato", 50), ("perro", 200)):
        (root / c).mkdir(parents=True)
        for i in range(per_class):
            Image.fromarray(np.full((12, 12, 3), value + i, dtype=np.uint8)).save(root / c / f"{i}.png")
    zpath = tmp_path / "imgs.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in root.rglob("*.png"):
            zf.write(f, f.relative_to(tmp_path / "imgs"))
    return zpath


def test_prepare_images_from_zip(tmp_path):
    b = dm.prepare_images(_make_image_zip(tmp_path), image_size=8)
    assert b.input_shape == (3, 8, 8)
    assert b.class_names == ["gato", "perro"]
    assert b.split.sizes() == {"train": 16, "val": 2, "test": 2}
    assert b.X_train.mean() == pytest.approx(0, abs=1e-4)
    assert len(b.raw_test) == 2


def test_zip_slip_is_rejected(tmp_path):
    zpath = tmp_path / "malo.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../fuera.txt", "x")
    with pytest.raises(ValueError):
        dm.extract_zip(zpath, tmp_path / "dest")


def test_builtin_mnist_bundle():
    b = dm.load_builtin("MNIST (2000 imágenes)")
    assert b.input_shape == (1, 28, 28)
    assert b.split.sizes() == {"train": 1600, "val": 200, "test": 200}
    assert np.bincount(b.y_test).tolist() == [20] * 10


def test_dataloaders_shapes():
    b = dm.load_builtin("Iris")
    loaders = b.dataloaders(batch_size=16)
    xb, yb = next(iter(loaders["train"]))
    assert tuple(xb.shape) == (16, 4) and yb.dtype.is_floating_point is False
