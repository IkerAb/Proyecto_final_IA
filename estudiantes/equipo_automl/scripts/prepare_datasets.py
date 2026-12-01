"""Descarga y prepara los datasets de prueba que vienen incluidos en `datasets/`.

Los archivos resultantes ya están versionados en el repo, así que este script solo hace falta
para regenerarlos. Es el único paso que usa Internet; la app y el Dockerfile no descargan nada.

    python scripts/prepare_datasets.py                 # descarga y regenera todo
    python scripts/prepare_datasets.py --raw-dir DIR   # usa archivos ya descargados en DIR

Datasets:
  * iris.csv              — 150 filas, 4 numéricas, clasificación de 3 clases (UCI).
  * winequality-red.csv   — 1599 filas, separador ';', regresión o clasificación (UCI).
  * mnist_subset/<d>/     — 200 imágenes PNG 28x28 por dígito (2000 en total), tomadas en orden
                            del conjunto de entrenamiento de MNIST.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets"

URLS = {
    "iris.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
    "winequality-red.csv": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "train-images.gz": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train-labels.gz": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
}
IRIS_HEADER = "sepal_length,sepal_width,petal_length,petal_width,species"
MNIST_PER_CLASS = 200


def fetch(raw_dir: Path) -> None:
    for name, url in URLS.items():
        dest = raw_dir / name
        if not dest.exists():
            print(f"Descargando {url}")
            urllib.request.urlretrieve(url, dest)


def build_iris(raw_dir: Path) -> None:
    lines = [ln.strip() for ln in (raw_dir / "iris.data").read_text().splitlines() if ln.strip()]
    (OUT / "iris.csv").write_text(IRIS_HEADER + "\n" + "\n".join(lines) + "\n")
    print(f"iris.csv: {len(lines)} filas")


def build_wine(raw_dir: Path) -> None:
    shutil.copyfile(raw_dir / "winequality-red.csv", OUT / "winequality-red.csv")
    print("winequality-red.csv copiado")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    _, dtype_code, ndim = struct.unpack(">HBB", data[:4])
    if dtype_code != 0x08:
        raise ValueError(f"{path.name}: tipo IDX inesperado {dtype_code:#x}")
    shape = struct.unpack(">" + "I" * ndim, data[4 : 4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def build_mnist(raw_dir: Path) -> None:
    images = _read_idx(raw_dir / "train-images.gz")
    labels = _read_idx(raw_dir / "train-labels.gz")
    dest = OUT / "mnist_subset"
    if dest.exists():
        shutil.rmtree(dest)
    counts = {d: 0 for d in range(10)}
    for img, lab in zip(images, labels):
        lab = int(lab)
        if counts[lab] >= MNIST_PER_CLASS:
            continue
        folder = dest / str(lab)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(folder / f"{lab}_{counts[lab]:04d}.png", optimize=True)
        counts[lab] += 1
        if all(c >= MNIST_PER_CLASS for c in counts.values()):
            break
    print(f"mnist_subset: {sum(counts.values())} imágenes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, help="carpeta con los archivos ya descargados")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = args.raw_dir or Path(tmp)
        fetch(raw_dir)
        build_iris(raw_dir)
        build_wine(raw_dir)
        build_mnist(raw_dir)


if __name__ == "__main__":
    main()
