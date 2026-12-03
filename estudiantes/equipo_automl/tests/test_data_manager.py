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


def test_read_csv_recovers_header_when_sniffer_misses(tmp_path, monkeypatch):
    """Tablas UCI cortas: si Sniffer niega el header, la heurística lo recupera."""
    path = tmp_path / "uci_like.csv"
    path.write_text(
        "buying,maint,doors,persons,lug_boot,safety,class\n"
        + "\n".join(f"vhigh,vhigh,{i % 5},{i % 4},small,low,unacc" for i in range(12))
    )

    def _deny_header(self, sample):  # noqa: ANN001
        return False

    monkeypatch.setattr(dm.csv.Sniffer, "has_header", _deny_header)
    df = dm.read_csv(path)
    assert list(df.columns) == [
        "buying", "maint", "doors", "persons", "lug_boot", "safety", "class",
    ]
    assert len(df) == 12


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


# ----------------------------------------------------------------- mejoras de limpieza


def _binary_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = (df.x1 + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return df


def test_numeric_text_column_with_a_few_invalid_values_stays_numeric():
    df = _binary_frame()
    df["x3"] = np.random.default_rng(1).normal(size=len(df)).round(2).astype(str)
    df.loc[5, "x3"], df.loc[9, "x3"] = "abc", "N/D"
    b = dm.prepare_tabular(df, "y", seed=0)
    pre = b.preprocessor
    assert "x3" in pre.numeric_cols_ and "x3" not in pre.ordinal_cols_ and "x3" not in pre.onehot_cols_
    assert 1 <= pre.coerced_cols_["x3"] <= 2  # los inválidos que cayeron en Train
    assert not np.isnan(b.X_train).any() and not np.isnan(b.X_test).any()
    assert any("no numéricos" in a for a in b.report["avisos"])


def test_genuinely_categorical_text_is_not_coerced_to_numeric():
    df = _binary_frame()
    df["color"] = np.random.default_rng(1).choice(["rojo", "azul"], len(df))
    b = dm.prepare_tabular(df, "y", seed=0)
    assert "color" in b.preprocessor.onehot_cols_ and not b.preprocessor.coerced_cols_


def test_sequential_and_named_numeric_ids_are_dropped_but_real_integers_are_kept():
    rng = np.random.default_rng(0)
    df = _binary_frame()
    df["id"] = np.arange(len(df))  # 0..N
    df["user_id"] = rng.choice(np.arange(10**6, 10**7), len(df), replace=False)  # único y disperso, pero se llama *_id
    df["edad"] = rng.integers(18, 80, len(df))  # entero con repeticiones: feature real
    df["salario"] = rng.choice(np.arange(10_000, 900_000), len(df), replace=False)  # único y disperso: feature real
    b = dm.prepare_tabular(df, "y", seed=0)
    dropped = b.preprocessor.dropped_cols_
    assert "id" in dropped and "user_id" in dropped
    assert "edad" in b.preprocessor.numeric_cols_ and "salario" in b.preprocessor.numeric_cols_


def test_text_column_with_almost_unique_values_is_dropped_as_identifier():
    df = _binary_frame(n=200)
    names = [f"cliente{i}" for i in range(190)] + [f"cliente{i}" for i in range(10)]  # 95 % únicos
    df["nombre"] = names
    b = dm.prepare_tabular(df, "y", seed=0)
    assert "identificador" in b.preprocessor.dropped_cols_["nombre"]


# ----------------------------------------------------------------- desbalance y avisos


def test_class_weights_are_inverse_to_train_frequency_and_none_for_regression():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=400), "y": rng.choice(["a", "b"], 400, p=[0.9, 0.1])})
    b = dm.prepare_tabular(df, "y", seed=0)
    counts = np.bincount(b.y_train)
    w = b.class_weights
    assert w.dtype == np.float32 and w.shape == (2,)
    assert w[counts.argmin()] > w[counts.argmax()]
    assert (w * counts).sum() == pytest.approx(len(b.y_train), rel=1e-4)  # ponderado, Train conserva su tamaño
    assert dm.load_builtin("Wine Quality (tinto)").class_weights is None
    assert dm.load_builtin("MNIST (2000 imágenes)").class_weights.tolist() == pytest.approx([1.0] * 10)


def test_report_has_class_distribution_and_warns_about_rare_classes_and_imbalance():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "y": rng.choice(["a", "b"], 300, p=[0.95, 0.05])})
    b = dm.prepare_tabular(df, "y", seed=0)
    dist = b.report["distribucion_clases"]
    assert set(dist) == {"train", "val", "test"} and sum(dist["test"].values()) == len(b.y_test)
    assert len(b.report["pesos_de_clase_sugeridos"]) == 2
    text = " ".join(b.report["avisos"])
    assert "Test" in text and "desbalanceadas" in text


def test_balanced_builtin_datasets_have_no_warnings():
    assert dm.load_builtin("Iris").report["avisos"] == []
    assert dm.load_builtin("MNIST (2000 imágenes)").report["avisos"] == []


# ----------------------------------------------------------------- partición en regresión


def test_regression_split_is_stratified_by_target_quantiles_and_val_test_are_balanced():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=1000), "y": rng.exponential(size=1000)})  # objetivo muy sesgado
    b = dm.prepare_tabular(df, "y", task="regression", seed=0)
    assert "cuantiles" in b.report["particion"]["estratificada_por"]
    top_decile = set(df["y"].nlargest(100).index)
    assert len(top_decile & set(b.split.val.tolist())) == 10
    assert len(top_decile & set(b.split.test.tolist())) == 10
    assert b.split.sizes() == {"train": 800, "val": 100, "test": 100}


def test_regression_stratification_can_be_disabled_and_skipped_for_tiny_data():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=30), "y": rng.normal(size=30)})
    assert dm.prepare_tabular(df, "y", task="regression", seed=0).report["particion"]["estratificada_por"] is None
    big = pd.DataFrame({"x": rng.normal(size=500), "y": rng.normal(size=500)})
    off = dm.prepare_tabular(big, "y", task="regression", seed=0, stratify_regression=False)
    assert off.report["particion"]["estratificada_por"] is None


def test_wine_val_and_test_sizes_are_balanced():
    sizes = dm.load_builtin("Wine Quality (tinto)").split.sizes()
    assert abs(sizes["val"] - sizes["test"]) <= 1


# ----------------------------------------------------------------- outliers


def test_clip_outliers_uses_train_percentiles_and_ignores_test_values():
    df = _binary_frame(n=500)
    b1 = dm.prepare_tabular(df, "y", seed=0, clip_outliers=(1, 99))
    tampered = df.copy()
    tampered.loc[b1.split.test, "x1"] = 1e6
    b2 = dm.prepare_tabular(tampered, "y", seed=0, clip_outliers=(1, 99))
    assert b1.preprocessor.clip_bounds_ == b2.preprocessor.clip_bounds_
    pre = b2.preprocessor
    lo, hi = pre.clip_bounds_["x1"]
    top = (hi - pre.center_["x1"]) / pre.scale_["x1"]
    assert b2.X_test[:, 0].max() == pytest.approx(top, rel=1e-4)  # 1e6 quedó recortado al percentil 99 de Train
    assert b1.report["preprocesamiento"]["recorte_outliers"]["percentiles"] == [1.0, 99.0]


def test_clip_outliers_is_off_by_default_and_validates_percentiles():
    b = dm.prepare_tabular(_binary_frame(), "y", seed=0)
    assert b.preprocessor.clip_bounds_ == {}
    for bad in ((99, 1), (-1, 50), (0, 101)):
        with pytest.raises(ValueError):
            dm.prepare_tabular(_binary_frame(), "y", seed=0, clip_outliers=bad)


def test_clip_does_not_collapse_indicator_columns():
    df = _binary_frame()
    df["flag"] = np.random.default_rng(2).integers(0, 2, len(df))
    b = dm.prepare_tabular(df, "y", seed=0, clip_outliers=(5, 95))
    assert "flag" not in b.preprocessor.clip_bounds_ and "x1" in b.preprocessor.clip_bounds_
    assert len(np.unique(b.X_train[:, b.feature_names.index("flag")])) == 2


# ----------------------------------------------------------------- fechas


def _date_frame(n=400):
    rng = np.random.default_rng(0)
    df = _binary_frame(n)
    df["fecha"] = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D")
    df["fecha"] = df["fecha"].dt.strftime("%Y-%m-%d")
    df["rango_edad"] = rng.choice(["18-25", "26-35", "36-50"], n)  # parece fecha pero no lo es
    return df


def test_date_column_is_expanded_to_year_month_weekday():
    df = _date_frame()
    b = dm.prepare_tabular(df, "y", seed=0)
    pre = b.preprocessor
    assert pre.date_cols_ == ["fecha"]
    assert {"fecha__anio", "fecha__mes", "fecha__dia_semana"} <= set(b.feature_names)
    assert "fecha" not in b.feature_names
    assert "fecha" in pre.raw_input_columns and "fecha__anio" not in pre.raw_input_columns
    # el DataFrame crudo (con la fecha como texto) se transforma igual que lo vio el modelo
    assert np.allclose(pre.transform(df.iloc[b.split.test]), b.X_test)


def test_age_ranges_are_not_mistaken_for_dates():
    b = dm.prepare_tabular(_date_frame(), "y", seed=0)
    assert "rango_edad" in b.preprocessor.onehot_cols_ and "rango_edad" not in b.preprocessor.date_cols_


def test_date_roundtrip_through_state_dict_and_missing_date_column_is_reported():
    df = _date_frame()
    b = dm.prepare_tabular(df, "y", seed=0, clip_outliers=(1, 99))
    clone = dm.preprocessor_from_state_dict(b.preprocessor.state_dict())
    assert clone.clip_outliers == (1.0, 99.0)
    assert np.allclose(clone.transform(df.iloc[b.split.test]), b.X_test)
    with pytest.raises(ValueError, match="Faltan columnas"):
        clone.transform(df.drop(columns="fecha").iloc[b.split.test])


def test_old_state_dict_without_new_fields_still_loads():
    df = _toy_frame()
    b = dm.prepare_tabular(df, "y", seed=0)
    state = b.preprocessor.state_dict()
    for key in ("date_cols_", "date_features_", "coerced_cols_", "clip_bounds_", "clip_outliers", "numeric_coerce_threshold"):
        state.pop(key)
    assert np.allclose(dm.preprocessor_from_state_dict(state).transform(df.iloc[b.split.test]), b.X_test)


# ----------------------------------------------------------------- duplicados con etiquetas distintas


def test_rows_with_same_features_and_different_label_are_removed_for_classification():
    df = _binary_frame(n=200)
    conflicting = df.iloc[:10].copy()
    conflicting["y"] = 1 - conflicting["y"]
    b = dm.prepare_tabular(pd.concat([df, conflicting], ignore_index=True), "y", seed=0)
    assert b.report["limpieza"]["conflictos_eliminados"] == 20  # las dos versiones de cada fila
    assert b.report["limpieza"]["filas_utilizables"] == 190
    assert any("mismas features" in a for a in b.report["avisos"])
    kept = dm.prepare_tabular(pd.concat([df, conflicting], ignore_index=True), "y", seed=0, drop_conflicting_duplicates=False)
    assert kept.report["limpieza"]["conflictos_eliminados"] == 0


def test_conflict_removal_does_not_apply_to_regression():
    df = pd.DataFrame({"x": np.tile(np.arange(50.0), 2), "y": np.arange(100.0)})
    b = dm.prepare_tabular(df, "y", task="regression", seed=0)
    assert b.report["limpieza"]["conflictos_eliminados"] == 0


# ----------------------------------------------------------------- imágenes y ZIP


def test_color_mode_detection_samples_across_classes(tmp_path):
    for cls, mode, n in (("a_gris", "L", 25), ("b_color", "RGB", 5)):
        (tmp_path / cls).mkdir()
        for i in range(n):
            size = (10, 10) if mode == "L" else (10, 10, 3)
            Image.fromarray(np.full(size, 100 + i, dtype=np.uint8)).save(tmp_path / cls / f"{i}.png")
    paths, _ = dm.list_image_folder(tmp_path)
    assert dm._detect_color_mode(paths) == "RGB"


def test_extract_zip_uses_registered_temp_dir_and_enforces_limits(tmp_path, monkeypatch):
    zpath = _make_image_zip(tmp_path)
    out = dm.extract_zip(zpath)
    assert out.is_dir() and out in dm._TEMP_DIRS  # se borra al salir del proceso
    monkeypatch.setattr(dm, "MAX_ZIP_FILES", 3)
    with pytest.raises(ValueError, match="demasiados archivos"):
        dm.extract_zip(zpath, tmp_path / "otro")
    monkeypatch.setattr(dm, "MAX_ZIP_FILES", 50_000)
    monkeypatch.setattr(dm, "MAX_ZIP_BYTES", 100)
    with pytest.raises(ValueError, match="MB"):
        dm.extract_zip(zpath, tmp_path / "otro2")
