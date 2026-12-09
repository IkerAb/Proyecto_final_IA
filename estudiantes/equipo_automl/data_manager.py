"""Data Manager — Integrante 1: canalización de datos y preprocesamiento.

Responsabilidades:
  * Parser de archivos: CSV (separador y codificación detectados) o carpetas/ZIP de imágenes
    organizadas como ``<raíz>/<clase>/<imagen>``.
  * Limpieza: filas sin objetivo, duplicados exactos, columnas constantes, tipo ID o con
    demasiados nulos; imputación de nulos (mediana / moda).
  * Encoding one-hot u ordinal de categóricas y escalado de numéricas.
  * Partición automática 80 % Train / 10 % Validation / 10 % Test (estratificada en
    clasificación).

Regla anti data leakage: **la partición ocurre antes de calcular cualquier estadístico**.
Medianas, modas, categorías, medias y desviaciones (de features, del objetivo y de los
píxeles) se ajustan únicamente con las filas de Train y luego se aplican, sin cambios, a
Validation y Test. Las únicas operaciones previas a la partición son por fila y no miran a
las demás (quitar filas sin objetivo y duplicados exactos), así que no filtran información.

Uso típico::

    bundle = prepare_dataset("datasets/iris.csv", target="species")
    loaders = bundle.dataloaders(batch_size=32)
"""

from __future__ import annotations

import atexit
import csv
import io
import re
import shutil
import tempfile
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from PIL import Image

Task = Literal["classification", "regression"]
Kind = Literal["tabular", "image"]

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"

SPLIT_RATIOS: tuple[float, float, float] = (0.8, 0.1, 0.1)
DEFAULT_SEED = 42
NA_TOKENS = ["", "NA", "N/A", "n/a", "na", "NaN", "nan", "null", "NULL", "None", "none", "?", "-"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
MAX_CLASSIFICATION_LEVELS = 20  # un objetivo entero con más valores distintos se trata como regresión

# Heurísticas de limpieza (todas se evalúan con las filas de Train).
NUMERIC_COERCE_THRESHOLD = 0.9  # una columna de texto con >=90 % de valores numéricos se trata como numérica
ID_UNIQUE_FRAC = 0.9  # una columna de texto con >=90 % de valores únicos se considera identificador
SEQUENTIAL_ID_DENSITY = 0.7  # enteros únicos que cubren >=70 % de su rango parecen un índice/ID
DATE_PARSE_THRESHOLD = 0.9  # una columna con >=90 % de fechas válidas se expande a año/mes/día de la semana
_ID_NAME = re.compile(r"^(id|idx|index|unnamed: ?0)$|_id$|^id_", re.IGNORECASE)
_DATE_SHAPE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")

# Avisos del reporte y límites de seguridad para ZIPs.
MIN_EVAL_PER_CLASS = 5  # menos ejemplos de una clase en Val o Test → aviso (métricas poco fiables)
MAX_ZIP_BYTES = 500 * 1024**2
MAX_ZIP_FILES = 50_000
IMBALANCE_WARN_RATIO = 3.0  # clase mayoritaria / minoritaria en Train a partir de la cual se avisa
REGRESSION_STRAT_BINS = 10  # cuantiles del objetivo para estratificar la partición en regresión

BUILTIN_DATASETS: dict[str, dict[str, Any]] = {
    "Iris": {
        "kind": "tabular",
        "path": DATASETS_DIR / "iris.csv",
        "target": "species",
        "task": "classification",
        "description": "150 flores, 4 medidas numéricas, 3 especies.",
    },
    "Wine Quality (tinto)": {
        "kind": "tabular",
        "path": DATASETS_DIR / "winequality-red.csv",
        "target": "quality",
        "task": "regression",
        "description": "1599 vinos, 11 medidas fisicoquímicas; calidad 3–8 (se puede tratar como clases).",
    },
    "MNIST (2000 imágenes)": {
        "kind": "image",
        "path": DATASETS_DIR / "mnist_subset",
        "target": None,
        "task": "classification",
        "description": "Dígitos manuscritos 28x28 en escala de grises, 200 por clase.",
    },
}


# ---------------------------------------------------------------------------
# Partición
# ---------------------------------------------------------------------------


@dataclass
class SplitIndices:
    """Índices (posicionales) de cada partición sobre los datos ya limpios."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def sizes(self) -> dict[str, int]:
        """Devuelve el conteo de filas por partición (``train``, ``val``, ``test``)."""
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def assert_disjoint(self) -> None:
        """Verifica que Train, Validation y Test no compartan ningún índice."""
        a, b, c = set(self.train.tolist()), set(self.val.tolist()), set(self.test.tolist())
        if a & b or a & c or b & c:
            raise AssertionError("Las particiones Train/Val/Test se solapan")


def _allocate(n: int, ratios: Sequence[float], tie_to_last: bool = False) -> list[int]:
    """Reparte ``n`` elementos según ``ratios`` con el método del mayor residuo.

    Si dos particiones empatan en residuo (típico de Val y Test, ambas 10 %), la extra va a la
    primera, o a la última con ``tie_to_last``. Al alternarlo entre grupos estratificados, Val y Test
    terminan con tamaños casi idénticos en lugar de que Val gane una fila por grupo.
    """
    raw = np.asarray(ratios, dtype=float) * n
    counts = np.floor(raw).astype(int)
    residual = np.round(raw - counts, 9)
    tiebreak = -np.arange(len(raw)) if tie_to_last else np.arange(len(raw))
    for i in np.lexsort((tiebreak, -residual))[: n - counts.sum()]:
        counts[i] += 1
    return counts.tolist()


def split_indices(
    n: int,
    ratios: Sequence[float] = SPLIT_RATIOS,
    seed: int = DEFAULT_SEED,
    stratify: Sequence[Any] | np.ndarray | None = None,
) -> SplitIndices:
    """Parte ``range(n)`` en Train/Val/Test de forma reproducible.

    Con ``stratify`` (las etiquetas de clase) cada clase se reparte por separado, así que las
    tres particiones conservan las proporciones de clases y toda clase aparece en Train.
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios debe tener 3 valores no negativos que sumen 1, no {ratios}")
    if n < 3:
        raise ValueError(f"Se necesitan al menos 3 filas para partir en Train/Val/Test (hay {n})")
    rng = np.random.default_rng(seed)

    if stratify is None:
        groups = [np.arange(n)]
    else:
        labels = np.asarray(stratify)
        if len(labels) != n:
            raise ValueError("stratify debe tener una etiqueta por fila")
        groups = [np.flatnonzero(labels == c) for c in pd.unique(labels)]

    parts: list[list[np.ndarray]] = [[], [], []]
    for g, idx in enumerate(groups):
        idx = rng.permutation(idx)
        n_tr, n_va, n_te = _allocate(len(idx), ratios, tie_to_last=bool(g % 2))
        if stratify is None:
            # Sin estratificar, Val y Test nunca quedan vacíos.
            n_va, n_te = max(n_va, 1), max(n_te, 1)
            n_tr = len(idx) - n_va - n_te
        elif n_tr == 0 and len(idx):
            # Una clase rara debe estar en Train: si no, el modelo no puede aprenderla.
            n_tr = 1
            if n_va:
                n_va -= 1
            else:
                n_te -= 1
        parts[0].append(idx[:n_tr])
        parts[1].append(idx[n_tr : n_tr + n_va])
        parts[2].append(idx[n_tr + n_va : n_tr + n_va + n_te])

    train, val, test = (rng.permutation(np.concatenate(p)).astype(np.int64) for p in parts)
    if stratify is not None and (len(val) == 0 or len(test) == 0):
        # Clases demasiado pequeñas para estratificar: se parte sin estratificar.
        return split_indices(n, ratios, seed, stratify=None)
    split = SplitIndices(train, val, test)
    split.assert_disjoint()
    return split


# ---------------------------------------------------------------------------
# Parser de archivos
# ---------------------------------------------------------------------------


def _as_path(source: Any) -> Path:
    """Acepta rutas, ``str`` u objetos de archivo de Gradio (con atributo ``name``/``path``)."""
    if isinstance(source, (str, Path)):
        return Path(source)
    for attr in ("path", "name"):
        if hasattr(source, attr):
            return Path(getattr(source, attr))
    raise TypeError(f"No sé leer una fuente de tipo {type(source).__name__}")


def _looks_like_header_row(values: Sequence[Any]) -> bool:
    """True si la fila parece nombres de columna (únicos y mayormente no numéricos)."""
    cells = [str(v).strip() for v in values]
    if len(cells) < 2 or any(cell == "" for cell in cells):
        return False
    if len(set(cells)) != len(cells):
        return False
    numericish = 0
    for cell in cells:
        try:
            float(cell)
            numericish += 1
        except ValueError:
            pass
    # Encabezado típico: casi ningún valor parsea como número puro.
    return numericish <= max(1, len(cells) // 4)


def read_csv(source: Any) -> pd.DataFrame:
    """Lee un CSV detectando separador (``, ; tab |``), codificación y encabezado."""
    raw = _as_path(source).read_bytes()
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not text.strip():
        raise ValueError("El archivo está vacío")

    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","
    try:
        has_header = csv.Sniffer().has_header(sample)
    except csv.Error:
        has_header = True

    # UCI / tablas cortas: el Sniffer a veces niega el header aunque la fila 0 sea textual.
    if not has_header:
        first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
        probe = next(csv.reader([first_line], delimiter=sep))
        if _looks_like_header_row(probe):
            has_header = True

    df = pd.read_csv(
        io.StringIO(text),
        sep=sep,
        header=0 if has_header else None,
        na_values=NA_TOKENS,
        keep_default_na=True,
        skipinitialspace=True,
    )
    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty or df.shape[1] < 2:
        raise ValueError("El CSV necesita al menos 2 columnas (features + objetivo) y 1 fila")
    return df


def infer_task(y: pd.Series) -> Task:
    """Clasificación si el objetivo es texto/booleano o entero con pocos valores; si no, regresión."""
    y = y.dropna()
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if np.allclose(y, np.round(y)) and y.nunique() <= MAX_CLASSIFICATION_LEVELS:
        return "classification"
    return "regression"


_TEMP_DIRS: list[Path] = []


def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


def extract_zip(source: Any, dest: Path | None = None) -> Path:
    """Descomprime un ZIP, rechazando rutas que salgan de la carpeta y ZIPs desproporcionados.

    Sin ``dest`` usa una carpeta temporal que se borra al terminar el proceso (las rutas de
    ``DataBundle.raw_test`` apuntan ahí, así que no se puede borrar antes).
    """
    with zipfile.ZipFile(_as_path(source)) as zf:
        members = zf.infolist()
        if len(members) > MAX_ZIP_FILES:
            raise ValueError(f"El ZIP tiene demasiados archivos ({len(members)} > {MAX_ZIP_FILES})")
        total = sum(m.file_size for m in members)
        if total > MAX_ZIP_BYTES:
            raise ValueError(f"El ZIP descomprimido pesa {total / 1024**2:.0f} MB (máximo {MAX_ZIP_BYTES // 1024**2} MB)")
        if dest is None:
            dest = Path(tempfile.mkdtemp(prefix="automl_imgs_"))
            _TEMP_DIRS.append(dest)
        dest = Path(dest)
        root = dest.resolve()
        for member in members:
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Ruta no permitida dentro del ZIP: {member.filename}")
        zf.extractall(dest)
    return dest


def _image_root(folder: Path) -> Path:
    """Baja por carpetas envoltorio (p. ej. ``datos/`` dentro del ZIP) hasta las de clases."""
    while True:
        children = [p for p in folder.iterdir() if not p.name.startswith((".", "__MACOSX"))]
        dirs = [p for p in children if p.is_dir()]
        files = [p for p in children if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if len(dirs) == 1 and not files:
            folder = dirs[0]
            continue
        return folder


def list_image_folder(source: Any) -> tuple[list[Path], list[str]]:
    """Devuelve ``(rutas, etiquetas)`` de una carpeta o ZIP con estructura ``<clase>/<imagen>``."""
    path = _as_path(source)
    if path.is_file() and path.suffix.lower() == ".zip":
        path = extract_zip(path)
    if not path.is_dir():
        raise ValueError(f"{path} no es una carpeta ni un ZIP")
    root = _image_root(path)
    paths, labels = [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for img in sorted(class_dir.rglob("*")):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS and not img.name.startswith("."):
                paths.append(img)
                labels.append(class_dir.name)
    if not paths:
        raise ValueError("No encontré imágenes con estructura <clase>/<imagen>")
    if len(set(labels)) < 2:
        raise ValueError("Se necesitan al menos 2 carpetas de clase")
    return paths, labels


def load_images(paths: Sequence[Path], image_size: int, mode: Literal["L", "RGB"]) -> np.ndarray:
    """Carga imágenes como arreglo ``(N, C, H, W)`` en ``float32`` con valores en [0, 1]."""
    out = np.empty((len(paths), 1 if mode == "L" else 3, image_size, image_size), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as img:
            arr = np.asarray(img.convert(mode).resize((image_size, image_size), Image.BILINEAR), dtype=np.float32)
        out[i] = (arr[None] if mode == "L" else arr.transpose(2, 0, 1)) / 255.0
    return out


def _detect_color_mode(paths: Sequence[Path], sample: int = 20) -> Literal["L", "RGB"]:
    """RGB si alguna imagen de la muestra es a color. La muestra se reparte por toda la lista
    (las rutas vienen ordenadas por clase, así que mirar solo las primeras vería una clase)."""
    picks = np.linspace(0, len(paths) - 1, num=min(sample, len(paths))).astype(int)
    for p in (paths[i] for i in picks):
        with Image.open(p) as img:
            if img.mode not in ("L", "1", "LA", "I", "I;16"):
                return "RGB"
    return "L"


# ---------------------------------------------------------------------------
# Preprocesadores (se ajustan SOLO con Train)
# ---------------------------------------------------------------------------


@dataclass
class TabularPreprocessor:
    """Imputación + encoding + escalado de features tabulares, y codificación del objetivo.

    Todos los atributos que terminan en ``_`` se calculan en :meth:`fit` con datos de Train.
    """

    task: Task
    max_onehot: int = 10
    max_null_frac: float = 0.5
    scaling: Literal["standard", "minmax", "none"] = "standard"
    scale_target: bool = True
    exclude_columns: tuple[str, ...] = ()
    ordinal_orders: dict[str, list[Any]] = field(default_factory=dict)
    numeric_coerce_threshold: float = NUMERIC_COERCE_THRESHOLD
    # (p_bajo, p_alto) en percentiles: recorta las numéricas a los percentiles de Train. None = sin recorte.
    clip_outliers: tuple[float, float] | None = None

    numeric_cols_: list[str] = field(default_factory=list)
    onehot_cols_: dict[str, list[str]] = field(default_factory=dict)
    ordinal_cols_: dict[str, list[str]] = field(default_factory=dict)
    dropped_cols_: dict[str, str] = field(default_factory=dict)
    impute_values_: dict[str, Any] = field(default_factory=dict)
    center_: dict[str, float] = field(default_factory=dict)
    scale_: dict[str, float] = field(default_factory=dict)
    date_cols_: list[str] = field(default_factory=list)
    date_features_: dict[str, list[str]] = field(default_factory=dict)
    coerced_cols_: dict[str, int] = field(default_factory=dict)
    clip_bounds_: dict[str, list[float]] = field(default_factory=dict)
    classes_: list[str] | None = None
    target_mean_: float = 0.0
    target_std_: float = 1.0
    fitted_rows_: int = 0

    def __post_init__(self) -> None:
        if self.clip_outliers is not None:
            lo, hi = self.clip_outliers
            if not 0 <= lo < hi <= 100:
                raise ValueError(f"clip_outliers debe ser (p_bajo, p_alto) con 0 <= p_bajo < p_alto <= 100, no {self.clip_outliers}")
            self.clip_outliers = (float(lo), float(hi))

    # ------------------------------ fechas ------------------------------

    @staticmethod
    def _parse_dates(s: pd.Series) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(s):
            return s
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(s, errors="coerce", format="mixed")

    def _detect_date_cols(self, X: pd.DataFrame) -> list[str]:
        """Columnas de texto cuyo contenido (casi todo) tiene forma de fecha ``aaaa-mm-dd``/``dd/mm/aaaa``.

        Se evita llamar fecha a rangos tipo ``18-25``: se exigen tres componentes. El orden día/mes
        ambiguo se interpreta como mes primero.
        """
        found = []
        for col in X.columns:
            s = X[col]
            if col in self.exclude_columns or col in self.ordinal_orders:
                continue
            if pd.api.types.is_datetime64_any_dtype(s):
                found.append(col)
                continue
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                continue
            values = s.dropna().astype(str)
            if values.empty:
                continue
            if values.str.match(_DATE_SHAPE).mean() < DATE_PARSE_THRESHOLD:
                continue
            if self._parse_dates(values).notna().mean() >= DATE_PARSE_THRESHOLD:
                found.append(col)
        return found

    def _expand_dates(self, X: pd.DataFrame) -> pd.DataFrame:
        """Sustituye cada columna de fecha por año, mes y día de la semana (numéricos)."""
        if not self.date_cols_:
            return X
        missing = [c for c in self.date_cols_ if c not in X.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing}")
        X = X.copy()
        for col in self.date_cols_:
            dt = self._parse_dates(X[col])
            year, month, weekday = self.date_features_[col]
            X[year] = dt.dt.year.astype("float64")
            X[month] = dt.dt.month.astype("float64")
            X[weekday] = dt.dt.dayofweek.astype("float64")
        return X.drop(columns=self.date_cols_)

    # ------------------------------ identificadores ------------------------------

    def _is_numeric_id(self, col: str, v: pd.Series) -> bool:
        """Enteros todos distintos que cubren casi todo su rango (0..N) o con nombre tipo ``id``."""
        v = v.dropna()
        n = len(v)
        if n <= self.max_onehot or v.nunique() != n or not np.allclose(v, np.round(v)):
            return False
        span = float(v.max() - v.min()) + 1.0
        return bool(n / span >= SEQUENTIAL_ID_DENSITY or _ID_NAME.search(str(col)))

    # ------------------------------ features ------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TabularPreprocessor":
        """Ajusta estadísticas de imputación, escalado, codificación y límites solo sobre Train."""
        self.fitted_rows_ = len(X)
        self.numeric_cols_, self.onehot_cols_, self.ordinal_cols_, self.dropped_cols_ = [], {}, {}, {}
        self.impute_values_, self.center_, self.scale_ = {}, {}, {}
        self.coerced_cols_, self.clip_bounds_ = {}, {}

        self.date_cols_ = self._detect_date_cols(X)
        self.date_features_ = {c: [f"{c}__anio", f"{c}__mes", f"{c}__dia_semana"] for c in self.date_cols_}
        X = self._expand_dates(X)
        n = len(X)

        for col in X.columns:
            s = X[col]
            if col in self.exclude_columns:
                self.dropped_cols_[col] = "excluida por el usuario"
                continue
            null_frac = s.isna().mean()
            if null_frac > self.max_null_frac:
                self.dropped_cols_[col] = f"{null_frac:.0%} de nulos en Train"
                continue

            is_numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            if not is_numeric and not pd.api.types.is_bool_dtype(s) and col not in self.ordinal_orders:
                # Texto con casi todo números ("12.5", "3", pero también "abc", "N/D"): es numérica
                # con basura, no categórica. Lo no convertible se vuelve nulo y se imputa.
                coerced = pd.to_numeric(s, errors="coerce")
                non_null = int(s.notna().sum())
                ok = int(coerced.notna().sum())
                if non_null and ok / non_null >= self.numeric_coerce_threshold:
                    if ok < non_null:
                        self.coerced_cols_[col] = non_null - ok
                    s, is_numeric = coerced, True

            if s.nunique(dropna=True) <= 1:
                self.dropped_cols_[col] = "constante en Train"
                continue

            if is_numeric and col not in self.ordinal_orders:
                if self._is_numeric_id(col, s):
                    self.dropped_cols_[col] = "parece un identificador (entero único y consecutivo, o llamado id/index)"
                    self.coerced_cols_.pop(col, None)
                    continue
                self.numeric_cols_.append(col)
                self.impute_values_[col] = float(s.median())
                continue

            values = s.dropna().astype(str)
            if col not in self.ordinal_orders and n > self.max_onehot and values.nunique() >= ID_UNIQUE_FRAC * len(values):
                self.dropped_cols_[col] = "parece un identificador (casi todos los valores son distintos)"
                continue
            self.impute_values_[col] = values.mode().iloc[0]
            if col in self.ordinal_orders:
                order = [str(v) for v in self.ordinal_orders[col]]
                missing = sorted(set(values) - set(order))
                self.ordinal_cols_[col] = order + missing
            elif values.nunique() <= self.max_onehot:
                self.onehot_cols_[col] = sorted(values.unique())
            else:
                # Muchas categorías: código ordinal por frecuencia en Train (más frecuente = 0).
                self.ordinal_cols_[col] = values.value_counts().index.tolist()

        if not (self.numeric_cols_ or self.onehot_cols_ or self.ordinal_cols_):
            raise ValueError("Después de la limpieza no queda ninguna feature utilizable")

        if self.clip_outliers is not None:
            lo, hi = self.clip_outliers
            for col in self.numeric_cols_:
                v = pd.to_numeric(X[col], errors="coerce").fillna(self.impute_values_[col]).to_numpy(dtype=float)
                if len(np.unique(v)) <= 2:  # indicadoras 0/1: recortar las colapsaría
                    continue
                low, high = np.percentile(v, [lo, hi])
                if high > low:
                    self.clip_bounds_[col] = [float(low), float(high)]

        scaled = self._ordinal_and_numeric(X)
        for col in scaled.columns:
            v = scaled[col].to_numpy(dtype=float)
            if self.scaling == "standard":
                center, scale = v.mean(), v.std()
            elif self.scaling == "minmax":
                center, scale = v.min(), v.max() - v.min()
            else:
                center, scale = 0.0, 1.0
            self.center_[col] = float(center)
            self.scale_[col] = float(scale) if scale > 1e-12 else 1.0

        self._fit_target(y)
        return self

    def _ordinal_and_numeric(self, X: pd.DataFrame) -> pd.DataFrame:
        """Columnas numéricas imputadas y ordinales codificadas (sin escalar)."""
        out = {}
        for col in self.numeric_cols_:
            v = pd.to_numeric(X[col], errors="coerce").fillna(self.impute_values_[col]).astype(float)
            if col in self.clip_bounds_:  # límites calculados con Train, aplicados igual a Val/Test
                v = v.clip(*self.clip_bounds_[col])
            out[col] = v
        for col, order in self.ordinal_cols_.items():
            mapping = {v: i for i, v in enumerate(order)}
            fill = mapping[str(self.impute_values_[col])]
            codes = X[col].map(lambda v: mapping.get(str(v), fill) if pd.notna(v) else fill)
            out[col] = codes.astype(float)
        return pd.DataFrame(out, index=X.index)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforma un DataFrame usando exclusivamente los parámetros ajustados en Train."""
        if not self.fitted_rows_:
            raise RuntimeError("Llama a fit() antes de transform()")
        X = self._expand_dates(X)
        missing = [c for c in self.input_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing}")
        blocks = []
        base = self._ordinal_and_numeric(X)
        if not base.empty:
            centers = np.array([self.center_[c] for c in base.columns])
            scales = np.array([self.scale_[c] for c in base.columns])
            blocks.append((base.to_numpy(dtype=float) - centers) / scales)
        for col, cats in self.onehot_cols_.items():
            values = X[col].where(X[col].notna(), self.impute_values_[col]).astype(str).to_numpy()
            # Una categoría nunca vista en Train queda como vector de ceros.
            blocks.append((values[:, None] == np.asarray(cats)[None, :]).astype(float))
        return np.hstack(blocks).astype(np.float32)

    @property
    def input_columns(self) -> list[str]:
        """Columnas que consume el modelo, ya con las fechas expandidas (``fecha__anio``…)."""
        return [*self.numeric_cols_, *self.ordinal_cols_, *self.onehot_cols_]

    @property
    def raw_input_columns(self) -> list[str]:
        """Columnas que debe traer un DataFrame crudo para :meth:`transform` (fechas sin expandir)."""
        derived = {name for names in self.date_features_.values() for name in names}
        raw = [c for c in self.input_columns if c not in derived]
        return raw + [c for c in self.date_cols_ if any(n in self.input_columns for n in self.date_features_[c])]

    @property
    def feature_names(self) -> list[str]:
        """Nombres finales de las columnas transformadas en orden posicional."""
        names = [*self.numeric_cols_, *self.ordinal_cols_]
        for col, cats in self.onehot_cols_.items():
            names += [f"{col}={c}" for c in cats]
        return names

    # ------------------------------ objetivo ------------------------------

    def _fit_target(self, y: pd.Series) -> None:
        if self.task == "classification":
            self.classes_ = sorted(y.astype(str).unique(), key=_natural_key)
        else:
            v = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
            self.classes_ = None
            if self.scale_target:
                self.target_mean_ = float(v.mean())
                std = float(v.std())
                self.target_std_ = std if std > 1e-12 else 1.0

    def transform_target(self, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve ``(y_codificado, máscara_válida)``.

        Clasificación: índices ``int64`` de forma ``(N,)``; una clase ausente en Train marca la fila
        como inválida. Regresión: ``float32`` de forma ``(N, 1)``, estandarizado con la media y
        desviación de Train.
        """
        if self.task == "classification":
            mapping = {c: i for i, c in enumerate(self.classes_ or [])}
            codes = y.astype(str).map(mapping)
            valid = codes.notna().to_numpy()
            return codes.fillna(-1).to_numpy(dtype=np.int64), valid
        v = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(v)
        return ((v - self.target_mean_) / self.target_std_).astype(np.float32).reshape(-1, 1), valid

    def inverse_target(self, y: np.ndarray) -> np.ndarray:
        """Regresa predicciones de regresión a las unidades originales."""
        return np.asarray(y, dtype=float) * self.target_std_ + self.target_mean_

    # ------------------------------ reporte y guardado ------------------------------

    def report(self) -> dict[str, Any]:
        """Resumen auditable de las transformaciones aprendidas en Train."""
        return {
            "ajustado_con_filas_train": self.fitted_rows_,
            "numericas_escaladas": self.numeric_cols_,
            "escalado": self.scaling,
            "one_hot": {c: len(v) for c, v in self.onehot_cols_.items()},
            "ordinales": {c: len(v) for c, v in self.ordinal_cols_.items()},
            "descartadas": self.dropped_cols_,
            "fechas_expandidas": self.date_features_,
            "numericas_con_valores_invalidos": self.coerced_cols_,
            "recorte_outliers": {
                "percentiles": list(self.clip_outliers) if self.clip_outliers else None,
                "columnas": {c: [round(b, 4) for b in bounds] for c, bounds in self.clip_bounds_.items()},
            },
            "imputacion": {c: v for c, v in self.impute_values_.items()},
            "n_features": len(self.feature_names),
            "clases": self.classes_,
            "objetivo_estandarizado": self.task == "regression" and self.scale_target,
        }

    def state_dict(self) -> dict[str, Any]:
        """Estado serializable a JSON (para guardarlo junto al checkpoint del modelo)."""
        return {"type": "tabular", **{k: _jsonable(v) for k, v in self.__dict__.items()}}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "TabularPreprocessor":
        """Reconstruye el preprocesador tabular desde un diccionario guardado."""
        state = {k: v for k, v in state.items() if k != "type"}
        state["exclude_columns"] = tuple(state.get("exclude_columns", ()))
        if state.get("clip_outliers") is not None:
            state["clip_outliers"] = tuple(state["clip_outliers"])
        return cls(**state)


@dataclass
class ImagePreprocessor:
    """Normalización por canal con media y desviación calculadas sobre los píxeles de Train."""

    image_size: int = 28
    mode: Literal["L", "RGB"] = "L"
    classes_: list[str] = field(default_factory=list)
    mean_: list[float] = field(default_factory=list)
    std_: list[float] = field(default_factory=list)
    fitted_rows_: int = 0

    def fit(self, X: np.ndarray, labels: Sequence[str]) -> "ImagePreprocessor":
        """Calcula media y desviación estándar por canal usando solo las imágenes de Train."""
        self.fitted_rows_ = len(X)
        self.mean_ = X.mean(axis=(0, 2, 3)).astype(float).tolist()
        self.std_ = [float(s) if s > 1e-12 else 1.0 for s in X.std(axis=(0, 2, 3))]
        self.classes_ = sorted(set(labels), key=_natural_key)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Normaliza imágenes aplicando media y desviación estándar aprendidas en Train."""
        if not self.fitted_rows_:
            raise RuntimeError("Llama a fit() antes de transform()")
        mean = np.asarray(self.mean_, dtype=np.float32)[None, :, None, None]
        std = np.asarray(self.std_, dtype=np.float32)[None, :, None, None]
        return ((X - mean) / std).astype(np.float32)

    def transform_target(self, labels: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Codifica etiquetas de clase a índices enteros y máscara de validez."""
        mapping = {c: i for i, c in enumerate(self.classes_)}
        codes = np.array([mapping.get(lbl, -1) for lbl in labels], dtype=np.int64)
        return codes, codes >= 0

    def report(self) -> dict[str, Any]:
        """Resumen auditable de estadísticas por canal y clases de imágenes."""
        return {
            "ajustado_con_filas_train": self.fitted_rows_,
            "tamano": f"{self.image_size}x{self.image_size}",
            "canales": 1 if self.mode == "L" else 3,
            "media_por_canal_train": [round(m, 4) for m in self.mean_],
            "desv_por_canal_train": [round(s, 4) for s in self.std_],
            "clases": self.classes_,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serializa el estado del preprocesador de imágenes para checkpoint."""
        return {"type": "image", **{k: _jsonable(v) for k, v in self.__dict__.items()}}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ImagePreprocessor":
        """Reconstruye el preprocesador de imágenes desde su ``state_dict``."""
        return cls(**{k: v for k, v in state.items() if k != "type"})


def preprocessor_from_state_dict(state: dict[str, Any]) -> TabularPreprocessor | ImagePreprocessor:
    """Instancia un preprocesador tabular o de imagen según ``state['type']``."""
    return (TabularPreprocessor if state["type"] == "tabular" else ImagePreprocessor).from_state_dict(state)


def augment_images(
    batch: Any,
    max_shift: float = 0.1,
    max_degrees: float = 10.0,
    generator: Any = None,
) -> Any:
    """Data augmentation para un lote ``(N, C, H, W)`` de Train (tensor de PyTorch).

    Cada imagen recibe un desplazamiento aleatorio de hasta ``max_shift`` (fracción del lado) y
    una rotación de hasta ``max_degrees``. Los bordes se rellenan repitiendo el píxel del borde,
    que en dígitos y fotos centradas es fondo. **Solo se aplica a Train**: Val y Test se evalúan
    con las imágenes originales para que las métricas sigan siendo comparables.
    """
    import math

    import torch
    import torch.nn.functional as F

    n = batch.shape[0]
    if n == 0:
        return batch
    opts = {"device": batch.device, "generator": generator}
    angle = (torch.rand(n, **opts) * 2 - 1) * math.radians(max_degrees)
    shift = (torch.rand(n, 2, **opts) * 2 - 1) * (2 * max_shift)  # affine_grid usa coordenadas en [-1, 1]
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], dim=1), torch.stack([sin, cos, shift[:, 1]], dim=1)], dim=1
    ).to(batch.dtype)
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    return F.grid_sample(batch, grid, padding_mode="border", align_corners=False)


# ---------------------------------------------------------------------------
# Paquete de datos listo para el motor de entrenamiento
# ---------------------------------------------------------------------------


@dataclass
class DataBundle:
    """Todo lo que necesitan el motor de entrenamiento (Integrante 2) y la UI (Integrante 3).

    * ``X_*``: ``float32``; ``(N, n_features)`` en tabular, ``(N, C, H, W)`` en imágenes.
    * ``y_*``: clasificación → ``int64`` ``(N,)`` con índices de clase;
      regresión → ``float32`` ``(N, 1)`` estandarizado (usar :meth:`inverse_target`).
    * ``n_outputs``: número de clases, o 1 en regresión.
    """

    kind: Kind
    task: Task
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: TabularPreprocessor | ImagePreprocessor
    split: SplitIndices
    raw_test: pd.DataFrame | list[Path]
    target: str | None
    seed: int
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Forma del tensor de entrada que espera la red neuronal."""
        return tuple(self.X_train.shape[1:])

    @property
    def n_outputs(self) -> int:
        """Número de neuronas de salida (clases o 1 en regresión)."""
        return len(self.class_names) if self.task == "classification" else 1

    @property
    def class_names(self) -> list[str] | None:
        """Nombres ordenados de clases o ``None`` en regresión."""
        return self.preprocessor.classes_

    @property
    def feature_names(self) -> list[str] | None:
        """Nombres de las variables transformadas en datos tabulares."""
        return self.preprocessor.feature_names if isinstance(self.preprocessor, TabularPreprocessor) else None

    def inverse_target(self, y: np.ndarray) -> np.ndarray:
        """Revierte el escalado del objetivo en regresión a sus unidades originales."""
        if self.task != "regression" or not isinstance(self.preprocessor, TabularPreprocessor):
            return np.asarray(y)
        return self.preprocessor.inverse_target(y)

    def arrays(self, split: Literal["train", "val", "test"]) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve ``(X, y)`` de la partición solicitada."""
        return getattr(self, f"X_{split}"), getattr(self, f"y_{split}")

    @property
    def class_weights(self) -> np.ndarray | None:
        """Pesos por clase para clases desbalanceadas, calculados SOLO con Train (``None`` en regresión).

        ``peso_c = N_train / (n_clases * n_train_c)``: 1.0 si hay balance perfecto y >1 para las clases
        raras. Uso en el motor: ``nn.CrossEntropyLoss(weight=torch.from_numpy(bundle.class_weights))``.
        """
        if self.task != "classification":
            return None
        counts = np.bincount(self.y_train, minlength=self.n_outputs).astype(float)
        weights = np.where(counts > 0, len(self.y_train) / (self.n_outputs * np.maximum(counts, 1)), 0.0)
        return weights.astype(np.float32)

    def class_distribution(self) -> dict[str, dict[str, int]] | None:
        """Ejemplos por clase en cada partición (``None`` en regresión)."""
        if self.task != "classification":
            return None
        names = self.class_names or []
        return {
            s: {str(n): int(c) for n, c in zip(names, np.bincount(self.arrays(s)[1], minlength=self.n_outputs))}
            for s in ("train", "val", "test")
        }

    def tensor_datasets(self):
        """Convierte ``train``, ``val`` y ``test`` en ``TensorDataset`` de PyTorch."""
        import torch
        from torch.utils.data import TensorDataset

        return {
            s: TensorDataset(torch.from_numpy(self.arrays(s)[0]), torch.from_numpy(self.arrays(s)[1]))
            for s in ("train", "val", "test")
        }

    def dataloaders(self, batch_size: int = 32, seed: int | None = None):
        """DataLoaders de PyTorch; solo Train se baraja, con un generador sembrado."""
        import torch
        from torch.utils.data import DataLoader

        gen = torch.Generator().manual_seed(self.seed if seed is None else seed)
        ds = self.tensor_datasets()
        return {
            "train": DataLoader(ds["train"], batch_size=batch_size, shuffle=True, generator=gen),
            "val": DataLoader(ds["val"], batch_size=batch_size, shuffle=False),
            "test": DataLoader(ds["test"], batch_size=batch_size, shuffle=False),
        }

    def summary(self) -> dict[str, Any]:
        """Resumen compacto del paquete de datos preparado."""
        return {
            "tipo": self.kind,
            "tarea": self.task,
            "objetivo": self.target,
            "particiones": self.split.sizes(),
            "forma_entrada": list(self.input_shape),
            "salidas": self.n_outputs,
            "clases": self.class_names,
            "semilla": self.seed,
            **self.report,
        }


def prepare_tabular(
    df: pd.DataFrame,
    target: str,
    task: Task | None = None,
    seed: int = DEFAULT_SEED,
    ratios: Sequence[float] = SPLIT_RATIOS,
    exclude_columns: Iterable[str] = (),
    max_onehot: int = 10,
    max_null_frac: float = 0.5,
    scaling: Literal["standard", "minmax", "none"] = "standard",
    scale_target: bool = True,
    drop_duplicates: bool = True,
    ordinal_orders: dict[str, list[Any]] | None = None,
    clip_outliers: tuple[float, float] | None = None,
    stratify_regression: bool = True,
    drop_conflicting_duplicates: bool = True,
) -> DataBundle:
    """Limpia, parte y preprocesa un DataFrame tabular sin data leakage.

    Novedades respecto a la versión base (todas opcionales y con valor por defecto):

    * ``clip_outliers=(1, 99)``: recorta las numéricas a esos percentiles *de Train*.
    * ``stratify_regression``: en regresión, estratifica la partición por cuantiles del objetivo.
    * ``drop_conflicting_duplicates``: en clasificación, quita las filas con las mismas features y
      etiquetas distintas (si no, una copia puede caer en Train y otra en Test con otra respuesta).
    """
    if target not in df.columns:
        raise ValueError(f"La columna objetivo '{target}' no existe")
    exclude_columns = tuple(exclude_columns)
    cleaning: dict[str, int] = {"filas_originales": len(df)}

    # 1) Operaciones por fila (no usan estadísticos de otras filas → no hay leakage).
    df = df[df[target].notna()]
    cleaning["sin_objetivo_eliminadas"] = cleaning["filas_originales"] - len(df)
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        cleaning["duplicados_eliminados"] = before - len(df)
    df = df.reset_index(drop=True)

    task = task or infer_task(df[target])
    if task == "regression" and not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"'{target}' no es numérica: no se puede usar regresión")

    # Mismas features y distinta etiqueta: ambigüedad que además cruza particiones. También es una
    # decisión por grupo de filas idénticas, sin estadísticos globales → no hay leakage.
    cleaning["conflictos_eliminados"] = 0
    features = [c for c in df.columns if c != target and c not in exclude_columns]
    if drop_conflicting_duplicates and task == "classification" and features:
        conflict = df.groupby(features, dropna=False, sort=False)[target].transform("nunique") > 1
        cleaning["conflictos_eliminados"] = int(conflict.sum())
        df = df[~conflict].reset_index(drop=True)
    cleaning["filas_utilizables"] = len(df)

    # 2) Partición ANTES de calcular cualquier estadístico.
    y_all = df[target]
    strat, strat_by = None, None
    if task == "classification":
        strat, strat_by = y_all.astype(str), "clases"
    elif stratify_regression:
        bins = min(REGRESSION_STRAT_BINS, len(df) // 20)  # >=20 filas por cuantil para que Val/Test lo vean
        if bins >= 2:
            # El rango (con desempate por orden) evita cuantiles repetidos en objetivos discretos.
            strat = pd.qcut(y_all.rank(method="first"), q=bins, labels=False).to_numpy()
            strat_by = f"{bins} cuantiles del objetivo"
    split = split_indices(len(df), ratios, seed, stratify=strat)
    X_all = df.drop(columns=[target])
    parts = {name: idx for name, idx in zip(("train", "val", "test"), (split.train, split.val, split.test))}

    # 3) Ajuste con Train y aplicación a las tres particiones.
    pre = TabularPreprocessor(
        task=task,
        max_onehot=max_onehot,
        max_null_frac=max_null_frac,
        scaling=scaling,
        scale_target=scale_target,
        exclude_columns=exclude_columns,
        ordinal_orders=dict(ordinal_orders or {}),
        clip_outliers=clip_outliers,
    ).fit(X_all.iloc[split.train], y_all.iloc[split.train])

    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dropped_unseen = {}
    for name, idx in parts.items():
        y_enc, valid = pre.transform_target(y_all.iloc[idx])
        X_enc = pre.transform(X_all.iloc[idx])
        dropped_unseen[name] = int((~valid).sum())
        arrays[name] = (X_enc[valid], y_enc[valid])
        parts[name] = idx[valid]
    split = SplitIndices(parts["train"], parts["val"], parts["test"])

    raw_test = df.iloc[split.test].reset_index(drop=True)
    bundle = DataBundle(
        kind="tabular",
        task=task,
        X_train=arrays["train"][0],
        y_train=arrays["train"][1],
        X_val=arrays["val"][0],
        y_val=arrays["val"][1],
        X_test=arrays["test"][0],
        y_test=arrays["test"][1],
        preprocessor=pre,
        split=split,
        raw_test=raw_test,
        target=target,
        seed=seed,
        report={
            "limpieza": cleaning | {"clase_no_vista_en_train": dropped_unseen},
            "particion": {"semilla": seed, "estratificada_por": strat_by},
            "preprocesamiento": pre.report(),
            "leakage": leakage_report(split, pre.fitted_rows_),
        },
    )
    _add_diagnostics(bundle)
    return bundle


def prepare_images(
    source: Any,
    image_size: int = 28,
    color_mode: Literal["auto", "L", "RGB"] = "auto",
    seed: int = DEFAULT_SEED,
    ratios: Sequence[float] = SPLIT_RATIOS,
) -> DataBundle:
    """Carga una carpeta/ZIP de imágenes por clase, la parte y normaliza con estadísticos de Train."""
    paths, labels = list_image_folder(source)
    mode = _detect_color_mode(paths) if color_mode == "auto" else color_mode
    split = split_indices(len(paths), ratios, seed, stratify=labels)
    X_all = load_images(paths, image_size, mode)
    labels_arr = np.asarray(labels)

    pre = ImagePreprocessor(image_size=image_size, mode=mode).fit(X_all[split.train], labels_arr[split.train])
    arrays = {}
    for name, idx in (("train", split.train), ("val", split.val), ("test", split.test)):
        y_enc, valid = pre.transform_target(labels_arr[idx].tolist())
        arrays[name] = (pre.transform(X_all[idx])[valid], y_enc[valid])

    counts = pd.Series(labels).value_counts().sort_index().to_dict()
    bundle = DataBundle(
        kind="image",
        task="classification",
        X_train=arrays["train"][0],
        y_train=arrays["train"][1],
        X_val=arrays["val"][0],
        y_val=arrays["val"][1],
        X_test=arrays["test"][0],
        y_test=arrays["test"][1],
        preprocessor=pre,
        split=split,
        raw_test=[paths[i] for i in split.test],
        target=None,
        seed=seed,
        report={
            "limpieza": {"imagenes": len(paths), "por_clase": counts},
            "particion": {"semilla": seed, "estratificada_por": "clases"},
            "preprocesamiento": pre.report(),
            "leakage": leakage_report(split, pre.fitted_rows_),
        },
    )
    _add_diagnostics(bundle)
    return bundle


def prepare_dataset(source: Any, target: str | None = None, **kwargs: Any) -> DataBundle:
    """Punto de entrada único: CSV → :func:`prepare_tabular`; carpeta o ZIP → :func:`prepare_images`."""
    path = _as_path(source)
    if path.is_dir() or path.suffix.lower() == ".zip":
        return prepare_images(path, **kwargs)
    df = read_csv(path)
    if target is None:
        target = df.columns[-1]
    return prepare_tabular(df, target, **kwargs)


def load_builtin(name: str, **kwargs: Any) -> DataBundle:
    """Prepara uno de los datasets incluidos en ``datasets/`` (ver :data:`BUILTIN_DATASETS`)."""
    spec = BUILTIN_DATASETS[name]
    if spec["kind"] == "image":
        return prepare_images(spec["path"], **kwargs)
    kwargs.setdefault("task", spec["task"])
    return prepare_tabular(read_csv(spec["path"]), spec["target"], **kwargs)


def _add_diagnostics(bundle: DataBundle) -> None:
    """Añade al reporte la distribución de clases, los pesos sugeridos y una lista de ``avisos``."""
    warnings_: list[str] = []
    dist = bundle.class_distribution()
    if dist is not None:
        bundle.report["distribucion_clases"] = dist
        bundle.report["pesos_de_clase_sugeridos"] = [round(float(w), 4) for w in bundle.class_weights]
        for part in ("val", "test"):
            few = {c: n for c, n in dist[part].items() if n < MIN_EVAL_PER_CLASS}
            if few:
                detail = ", ".join(f"'{c}': {n}" for c, n in few.items())
                warnings_.append(
                    f"{part.capitalize()} tiene menos de {MIN_EVAL_PER_CLASS} ejemplos en algunas clases ({detail}): "
                    "sus métricas serán poco fiables."
                )
        train_counts = [n for n in dist["train"].values() if n > 0]
        if train_counts and max(train_counts) / min(train_counts) >= IMBALANCE_WARN_RATIO:
            warnings_.append(
                f"Clases desbalanceadas en Train ({max(train_counts)} vs {min(train_counts)} ejemplos): "
                "activa «Pesos por clase» al entrenar (usa bundle.class_weights) y mira el F1 macro, "
                "no solo el accuracy."
            )
    pre_report = bundle.report.get("preprocesamiento", {})
    if pre_report.get("numericas_con_valores_invalidos"):
        cols = ", ".join(f"'{c}' ({n})" for c, n in pre_report["numericas_con_valores_invalidos"].items())
        warnings_.append(f"Valores no numéricos tratados como nulos en columnas numéricas: {cols}.")
    conflicts = bundle.report.get("limpieza", {}).get("conflictos_eliminados", 0)
    if conflicts:
        warnings_.append(f"Se eliminaron {conflicts} filas con las mismas features y etiquetas distintas.")
    bundle.report["avisos"] = warnings_


def leakage_report(split: SplitIndices, fitted_rows: int) -> dict[str, Any]:
    """Comprobaciones explícitas de que Val/Test no participaron en el ajuste."""
    split.assert_disjoint()
    return {
        "particiones_disjuntas": True,
        "estadisticos_ajustados_solo_con_train": fitted_rows == len(split.train),
        "filas_usadas_para_ajustar": fitted_rows,
    }


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _natural_key(value: Any) -> tuple:
    """Ordena '2' antes que '10' y números antes que texto."""
    s = str(value)
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value
