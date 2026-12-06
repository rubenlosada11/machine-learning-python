"""Funciones auxiliares del clasificador de perros y gatos.

Agrupa la configuración común (rutas, tamaño de imagen, clases, semilla) y las
funciones reutilizadas por `src/app.py` y `src/explore.ipynb`:

- Descarga y auditoría del dataset.
- División reproducible train / validation / test (70/15/15, estratificada).
- Construcción de los pipelines `tf.data` con `image_dataset_from_directory`.
- Construcción del modelo EfficientNetB0.
- Predicción sobre una imagen individual.

Todas las rutas se resuelven a partir de la raíz del proyecto, por lo que los
scripts funcionan independientemente del directorio desde el que se lancen.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_URL = "https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip"
DATA_MD5 = "d76aa074be975ab4e4ad94e1f862b478"  # hash publicado por el servidor

RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "dogs-vs-cats.zip"
RAW_TRAIN_DIR = RAW_DIR / "dogs-vs-cats" / "train"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"  # índices CSV (se versionan en Git)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# El README de 4Geeks menciona 200x200, pero EfficientNetB0 se define con
# input_shape=(224, 224, 3): se adopta 224x224 en todo el pipeline.
IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)

# Orden alfabético = orden que asigna image_dataset_from_directory a las
# subcarpetas -> cat = 0, dog = 1. La neurona 0 del softmax es "cat".
CLASS_NAMES = ["cat", "dog"]

SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

FILENAME_PATTERN = re.compile(r"^(cat|dog)\.(\d+)\.jpg$")


# ---------------------------------------------------------------------------
# Descarga y auditoría
# ---------------------------------------------------------------------------
def md5sum(path: Path, chunk_size: int = 1 << 20) -> str:
    """Calcula el MD5 de un archivo leyendo por bloques (no lo carga entero)."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(force: bool = False) -> Path:
    """Descarga y descomprime el dataset en data/raw/ si no existe todavía.

    Comprueba el MD5 del ZIP y omite los metadatos de macOS (__MACOSX,
    .DS_Store) que incluye el archivo original.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force or not ZIP_PATH.exists():
        print(f"Descargando {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    checksum = md5sum(ZIP_PATH)
    if checksum != DATA_MD5:
        raise RuntimeError(f"MD5 inesperado ({checksum}); el ZIP puede estar corrupto.")

    if force or not RAW_TRAIN_DIR.exists():
        with zipfile.ZipFile(ZIP_PATH) as zf:
            members = [
                m for m in zf.namelist()
                if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")
            ]
            zf.extractall(RAW_DIR, members=members)
    return RAW_TRAIN_DIR


def audit_images(train_dir: Path = RAW_TRAIN_DIR) -> pd.DataFrame:
    """Recorre todas las imágenes y devuelve una tabla con sus características.

    Para cada archivo se comprueba que el nombre siga el patrón `clase.N.jpg`
    y que Pillow pueda verificar y decodificar la imagen, y se calcula su MD5
    para localizar duplicados exactos. Solo se mantiene una imagen en memoria
    cada vez.
    """
    from PIL import Image

    rows = []
    for path in sorted(train_dir.iterdir()):
        match = FILENAME_PATTERN.match(path.name)
        row = {
            "filename": path.name,
            "label": match.group(1) if match else None,
            "valid_name": bool(match),
            "bytes": path.stat().st_size,
            "md5": md5sum(path),  # permite detectar duplicados exactos
            "valid_image": False,
            "format": None, "mode": None, "width": None, "height": None,
            "error": None,
        }
        try:
            with Image.open(path) as img:
                img.verify()  # detecta archivos truncados o corruptos
            with Image.open(path) as img:  # verify() invalida el objeto
                img.load()
                row.update(format=img.format, mode=img.mode,
                           width=img.width, height=img.height, valid_image=True)
        except Exception as exc:  # noqa: BLE001 - registramos cualquier fallo
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# División train / val / test
# ---------------------------------------------------------------------------
def make_splits(metadata: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Divide las imágenes válidas en train/val/test (70/15/15) estratificando.

    Antes se eliminan los duplicados exactos. Se divide en dos pasos con scikit-learn: primero se separa el 70 % de
    entrenamiento y después el 30 % restante se reparte a partes iguales
    entre validación y test. La semilla fija hace el resultado reproducible.
    """
    from sklearn.model_selection import train_test_split

    valid = metadata[metadata["valid_image"] & metadata["valid_name"]]
    # Duplicados exactos: se conserva una sola copia (la de menor nombre) para
    # que una misma imagen no pueda acabar en train y en test a la vez.
    valid = valid.sort_values("filename").drop_duplicates("md5", keep="first")
    valid = valid[["filename", "label"]].reset_index(drop=True)

    holdout = SPLIT_FRACTIONS["val"] + SPLIT_FRACTIONS["test"]
    train_df, rest_df = train_test_split(
        valid, test_size=holdout, stratify=valid["label"], random_state=seed)
    val_df, test_df = train_test_split(
        rest_df, test_size=SPLIT_FRACTIONS["test"] / holdout,
        stratify=rest_df["label"], random_state=seed)

    return {name: df.sort_values("filename").reset_index(drop=True)
            for name, df in {"train": train_df, "val": val_df, "test": test_df}.items()}


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(SPLITS_DIR / f"{name}.csv", index=False)


def load_splits() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(SPLITS_DIR / f"{name}.csv") for name in SPLIT_FRACTIONS}


def materialize_split_dirs(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Crea data/processed/<split>/<clase>/ con enlaces duros a las imágenes.

    `image_dataset_from_directory` necesita una carpeta por clase. Los enlaces
    duros (hard links) apuntan a los mismos bytes del disco, de modo que no se
    duplican los ~550 MB de imágenes. Si el sistema de archivos no admite
    enlaces, se recurre a una copia.
    """
    import shutil

    counts = {}
    for name, df in splits.items():
        expected = set()
        for filename, label in zip(df["filename"], df["label"]):
            dst = PROCESSED_DIR / name / label / filename
            expected.add(dst)
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(RAW_TRAIN_DIR / filename, dst)
            except OSError:
                shutil.copy2(RAW_TRAIN_DIR / filename, dst)
        # Elimina restos de una división anterior para que coincida con el CSV
        for stale in (PROCESSED_DIR / name).glob("*/*.jpg"):
            if stale not in expected:
                stale.unlink()
        counts[name] = len(expected)
    return counts


# ---------------------------------------------------------------------------
# Pipeline de datos
# ---------------------------------------------------------------------------
def load_datasets(batch_size: int = 32, seed: int = SEED):
    """Devuelve los datasets tf.data de train, val y test.

    - Carga progresiva por lotes desde disco (no se cargan las 25.000 imágenes
      en RAM).
    - Redimensionado a 224x224 con interpolación bilineal, 3 canales RGB.
    - Etiquetas one-hot (label_mode="categorical") con el orden CLASS_NAMES.
    - Los valores quedan en float32 [0, 255]: EfficientNetB0 de Keras incluye
      su propia capa Rescaling(1/255) al principio de la red.
    - Solo el conjunto de entrenamiento se baraja.
    """
    import tensorflow as tf
    from keras.utils import image_dataset_from_directory

    datasets = {}
    for name in SPLIT_FRACTIONS:
        ds = image_dataset_from_directory(
            PROCESSED_DIR / name,
            labels="inferred",
            label_mode="categorical",
            class_names=CLASS_NAMES,
            color_mode="rgb",
            batch_size=batch_size,
            image_size=IMG_SIZE,
            interpolation="bilinear",
            shuffle=(name == "train"),
            seed=seed,
            verbose=False,
        )
        datasets[name] = ds.prefetch(tf.data.AUTOTUNE)
        datasets[name].file_paths = ds.file_paths  # se conserva para el análisis
    return datasets


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def build_model(learning_rate: float = 1e-3):
    """Construye y compila el clasificador EfficientNetB0 del enunciado.

    EfficientNetB0 (sin capa superior, weights=None, entrada 224x224x3)
    -> GlobalAveragePooling2D -> Dense(128, relu) -> Dense(2, softmax)
    """
    from keras import Input
    from keras.applications import EfficientNetB0
    from keras.layers import Dense, GlobalAveragePooling2D
    from keras.metrics import CategoricalAccuracy, Precision, Recall
    from keras.models import Sequential
    from keras.optimizers import Adam

    model = Sequential(name="efficientnetb0_dogs_vs_cats")
    model.add(Input(shape=INPUT_SHAPE))
    model.add(EfficientNetB0(include_top=False, weights=None, input_shape=INPUT_SHAPE))
    model.add(GlobalAveragePooling2D())
    model.add(Dense(units=128, activation="relu"))
    model.add(Dense(units=2, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",  # etiquetas one-hot
        metrics=[
            CategoricalAccuracy(name="accuracy"),
            # Precision/Recall sobre la clase "dog" (índice 1) durante el
            # entrenamiento; el informe por clase completo se hace en la
            # evaluación final con scikit-learn.
            Precision(class_id=1, name="precision_dog"),
            Recall(class_id=1, name="recall_dog"),
        ],
    )
    return model


# ---------------------------------------------------------------------------
# Inferencia
# ---------------------------------------------------------------------------
def load_image_for_model(path: str | Path) -> np.ndarray:
    """Prepara una imagen con las mismas convenciones que el entrenamiento.

    Reproduce las operaciones internas de `image_dataset_from_directory`
    (decodificación con TensorFlow a 3 canales RGB y `tf.image.resize`
    bilineal a 224x224). Usar PIL aquí daría píxeles ligeramente distintos.
    Devuelve un array float32 de forma (1, 224, 224, 3) con valores [0, 255].
    """
    import tensorflow as tf

    raw = tf.io.read_file(str(path))
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    return np.expand_dims(img.numpy().astype("float32"), axis=0)


def predict_image(model, path: str | Path) -> dict:
    """Predice la clase de una imagen y devuelve las dos probabilidades."""
    probs = model.predict(load_image_for_model(path), verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        "image": str(path),
        "predicted_class": CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
    }


def plot_history(histories: dict[str, pd.DataFrame], path: Path | None = None,
                 best_epochs: dict[str, int] | None = None):
    """Dibuja loss y accuracy de train (línea continua) y validación (discontinua).

    `histories` admite varios entrenamientos (p. ej. referencia y optimizado),
    cada uno con un color propio; `best_epochs` marca la mejor época (1-based).
    """
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for (name, hist), color in zip(histories.items(), colors):
        epochs = np.arange(1, len(hist) + 1)
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            ax.plot(epochs, hist[metric], color=color, linewidth=2, label=f"{name} · train")
            ax.plot(epochs, hist[f"val_{metric}"], color=color, linewidth=2, linestyle="--",
                    marker="o", markersize=5, label=f"{name} · validation")
            if best_epochs and name in best_epochs:
                ax.axvline(best_epochs[name], color=color, linewidth=1, alpha=0.6, linestyle=":")
    for ax, title in zip(axes, ["Pérdida (categorical cross-entropy)", "Accuracy"]):
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Época")
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("loss")
    axes[1].set_ylabel("accuracy")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


def rel(path: str | Path) -> str:
    """Ruta relativa a la raíz del proyecto (con "/"), o absoluta si está fuera."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
