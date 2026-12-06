"""Pipeline del Clasificador de imágenes de perros y gatos (EfficientNetB0).

Uso (desde la raíz del proyecto, con el entorno virtual activado):

    python src/app.py prepare            # descarga, audita y divide el dataset
    python src/app.py train-baseline     # entrenamiento inicial sin callbacks
    python src/app.py train              # entrenamiento con ModelCheckpoint + EarlyStopping
    python src/app.py evaluate           # evaluación final sobre el conjunto de test
    python src/app.py predict RUTA.jpg   # predicción sobre una imagen individual
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta logs informativos de TF
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # acentos correctos en la consola de Windows

import utils  # noqa: E402  (src/ está en sys.path al ejecutar src/app.py)


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def cmd_prepare(args: argparse.Namespace) -> None:
    utils.download_dataset()

    metadata_path = utils.INTERIM_DIR / "image_metadata.csv"
    if metadata_path.exists() and not args.force_audit:
        import pandas as pd
        metadata = pd.read_csv(metadata_path)
        print(f"Auditoría reutilizada de {utils.rel(metadata_path)}")
    else:
        print("Auditando las imágenes (puede tardar unos minutos)...")
        metadata = utils.audit_images()
        utils.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        metadata.to_csv(metadata_path, index=False)

    dup_mask = metadata.duplicated("md5", keep=False)
    splits = utils.make_splits(metadata)
    utils.save_splits(splits)
    counts = utils.materialize_split_dirs(splits)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": utils.DATA_URL,
        "zip_md5": utils.DATA_MD5,
        "total_files": int(len(metadata)),
        "per_class": {k: int(v) for k, v in metadata["label"].value_counts().items()},
        "invalid_names": int((~metadata["valid_name"]).sum()),
        "invalid_images": int((~metadata["valid_image"]).sum()),
        "formats": {k: int(v) for k, v in metadata["format"].value_counts().items()},
        "color_modes": {k: int(v) for k, v in metadata["mode"].value_counts().items()},
        "duplicate_files": int(dup_mask.sum()),
        "duplicate_groups": int(metadata.loc[dup_mask, "md5"].nunique()),
        "duplicates_removed": int(dup_mask.sum() - metadata.loc[dup_mask, "md5"].nunique()),
        "width": metadata["width"].describe().round(1).to_dict(),
        "height": metadata["height"].describe().round(1).to_dict(),
        "aspect_ratio": (metadata["width"] / metadata["height"]).describe().round(3).to_dict(),
        "split_seed": utils.SEED,
        "split_fractions": utils.SPLIT_FRACTIONS,
        "split_sizes": counts,
        "split_per_class": {name: {k: int(v) for k, v in df["label"].value_counts().sort_index().items()}
                            for name, df in splits.items()},
    }
    utils.save_json(report, utils.REPORTS_DIR / "dataset_report.json")

    print(f"Imágenes: {report['total_files']} -> {report['per_class']}")
    print(f"Inválidas: nombres={report['invalid_names']} imágenes={report['invalid_images']}")
    print(f"Duplicados exactos eliminados: {report['duplicates_removed']}")
    for name, per_class in report["split_per_class"].items():
        print(f"  {name:5s}: {counts[name]:6d} {per_class}")


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def make_epoch_timer():
    """Callback mínimo que añade al historial la duración de cada época (s)."""
    import time

    import keras

    class EpochTimer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            if logs is not None:
                logs["epoch_seconds"] = round(time.time() - self._t0, 1)

    return EpochTimer()


def run_training(run_name: str, epochs: int, batch_size: int, use_callbacks: bool,
                 patience: int, smoke: bool = False) -> None:
    """Entrena el modelo con train y lo monitoriza con validation.

    El conjunto de test NO se carga aquí: no interviene ni en el entrenamiento
    ni en la selección del mejor modelo.
    """
    import keras
    import pandas as pd
    import tensorflow as tf

    keras.utils.set_random_seed(utils.SEED)  # pesos iniciales y barajado reproducibles
    datasets = utils.load_datasets(batch_size=batch_size)
    train_ds, val_ds = datasets["train"], datasets["val"]
    if smoke:  # prueba rápida del pipeline con unos pocos batches
        run_name += "_smoke"
        train_ds, val_ds = train_ds.take(4), val_ds.take(2)

    model = utils.build_model()
    run_dir = utils.MODELS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    history_csv = utils.REPORTS_DIR / f"history_{run_name}.csv"
    history_csv.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        make_epoch_timer(),
        keras.callbacks.CSVLogger(str(history_csv), append=True),
        # Permite reanudar desde la última época completada si el proceso se
        # interrumpe; no influye en la selección del modelo.
        keras.callbacks.BackupAndRestore(str(run_dir / "backup")),
    ]
    if use_callbacks:
        callbacks += [
            keras.callbacks.ModelCheckpoint(
                filepath=str(run_dir / "best_model.keras"),
                monitor="val_loss", mode="min",
                save_best_only=True,  # solo sobrescribe si val_loss mejora
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=patience,
                restore_best_weights=True, verbose=1,
            ),
        ]
    if history_csv.exists() and not (run_dir / "backup").exists():
        history_csv.unlink()  # historial de una ejecución anterior ya terminada

    print(f"[{run_name}] TF {tf.__version__} · batch={batch_size} · epochs={epochs} · "
          f"callbacks={'ModelCheckpoint+EarlyStopping' if use_callbacks else 'ninguno'}")
    start = datetime.now()
    # shuffle=False: el dataset de train ya se baraja en cada época (tf.data)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks,
              shuffle=False, verbose=2)
    elapsed = (datetime.now() - start).total_seconds()

    hist = pd.read_csv(history_csv)
    hist["epoch"] = hist["epoch"] + 1  # CSVLogger numera desde 0
    hist.to_csv(history_csv, index=False)
    best_idx = int(hist["val_loss"].idxmin())

    model.save(run_dir / "final_model.keras")  # con EarlyStopping: pesos de la mejor época
    summary = {
        "run": run_name,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "epochs_requested": epochs,
        "epochs_run": int(len(hist)),
        "batch_size": batch_size,
        "callbacks": ["ModelCheckpoint", "EarlyStopping"] if use_callbacks else [],
        "patience": patience if use_callbacks else None,
        "best_epoch_by_val_loss": int(hist.loc[best_idx, "epoch"]),
        "best_val_loss": float(hist.loc[best_idx, "val_loss"]),
        "best_val_accuracy": float(hist.loc[best_idx, "val_accuracy"]),
        "last_epoch": {k: float(v) for k, v in hist.iloc[-1].items()},
        "training_seconds_this_session": round(elapsed, 1),
        "training_seconds_total": float(hist["epoch_seconds"].sum()),
    }
    utils.save_json(summary, utils.REPORTS_DIR / f"training_{run_name}.json")
    utils.plot_history({run_name: hist}, utils.REPORTS_DIR / "figures" / f"history_{run_name}.png",
                       best_epochs={run_name: summary["best_epoch_by_val_loss"]})
    print(f"[{run_name}] mejor época={summary['best_epoch_by_val_loss']} "
          f"val_loss={summary['best_val_loss']:.4f} val_acc={summary['best_val_accuracy']:.4f}")


def cmd_train_baseline(args: argparse.Namespace) -> None:
    run_training("baseline", args.epochs, args.batch_size, use_callbacks=False, patience=0,
                 smoke=args.smoke)


def cmd_train(args: argparse.Namespace) -> None:
    run_training("optimized", args.epochs, args.batch_size, use_callbacks=True,
                 patience=args.patience, smoke=args.smoke)


# ---------------------------------------------------------------------------
# Evaluación final (único uso del conjunto de test)
# ---------------------------------------------------------------------------
BEST_CHECKPOINT = utils.MODELS_DIR / "optimized" / "best_model.keras"
FINAL_MODEL = utils.MODELS_DIR / "dogs_vs_cats_efficientnetb0.keras"
FINAL_METADATA = utils.MODELS_DIR / "dogs_vs_cats_efficientnetb0.json"


def check_model(model) -> dict:
    """Comprueba que el modelo cargado tiene la arquitectura del enunciado."""
    layers = [type(layer).__name__ for layer in model.layers]
    expected = ["Functional", "GlobalAveragePooling2D", "Dense", "Dense"]
    assert layers == expected, f"Arquitectura inesperada: {layers}"
    assert model.layers[0].name == "efficientnetb0", model.layers[0].name
    assert tuple(model.input_shape) == (None, *utils.INPUT_SHAPE), model.input_shape
    assert tuple(model.output_shape) == (None, 2), model.output_shape
    assert model.layers[-1].get_config()["activation"] == "softmax"
    return {"layers": [layer.name for layer in model.layers], "params": int(model.count_params()),
            "input_shape": list(model.input_shape[1:]), "output_shape": list(model.output_shape[1:])}


def cmd_evaluate(args: argparse.Namespace) -> None:
    import keras
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 log_loss, precision_recall_fscore_support)

    fig_dir = utils.REPORTS_DIR / "figures"
    model_path = Path(args.model).resolve()
    print(f"Cargando {utils.rel(model_path)}")
    model = keras.models.load_model(model_path)
    arch = check_model(model)
    print(f"Arquitectura verificada: {arch['layers']} · {arch['params']:,} parámetros")

    # Los pesos del checkpoint deben coincidir con los restaurados por EarlyStopping
    final_run_model = model_path.parent / "final_model.keras"
    weights_match = None
    if final_run_model.exists():
        other = keras.models.load_model(final_run_model)
        diffs = [float(np.max(np.abs(a - b))) for a, b in zip(model.get_weights(), other.get_weights())]
        weights_match = max(diffs) == 0.0
        print(f"Pesos checkpoint == pesos restaurados por EarlyStopping: {weights_match}")
        del other

    test_ds = utils.load_datasets(batch_size=args.batch_size)["test"]
    paths = test_ds.file_paths

    # 1) Métricas calculadas por Keras
    keras_metrics = model.evaluate(test_ds, return_dict=True, verbose=2)

    # 2) Predicciones (el test no se baraja: el orden coincide con file_paths)
    probs, y_true = [], []
    for x, y in test_ds:
        probs.append(model.predict_on_batch(x))
        y_true.append(np.argmax(y.numpy(), axis=1))
    probs, y_true = np.concatenate(probs), np.concatenate(y_true)
    y_pred = probs.argmax(axis=1)
    folder_labels = np.array([utils.CLASS_NAMES.index(Path(p).parent.name) for p in paths])
    assert np.array_equal(folder_labels, y_true), "Etiquetas desalineadas con file_paths"

    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report_txt = classification_report(y_true, y_pred, target_names=utils.CLASS_NAMES, digits=4)
    print(report_txt)
    print("Matriz de confusión (filas = real, columnas = predicho):\n", cm)

    preds = pd.DataFrame({
        "filename": [Path(p).name for p in paths],
        "true": [utils.CLASS_NAMES[i] for i in y_true],
        "pred": [utils.CLASS_NAMES[i] for i in y_pred],
        "prob_cat": probs[:, 0].round(6), "prob_dog": probs[:, 1].round(6),
    })
    preds["confidence"] = probs.max(axis=1).round(6)
    preds["correct"] = preds["true"] == preds["pred"]
    meta = pd.read_csv(utils.INTERIM_DIR / "image_metadata.csv")[["filename", "width", "height"]]
    preds = preds.merge(meta, on="filename", how="left")
    preds.to_csv(utils.REPORTS_DIR / "test_predictions.csv", index=False)

    # Análisis de errores por tamaño original de la imagen
    preds["min_side"] = preds[["width", "height"]].min(axis=1)
    size_bins = pd.cut(preds["min_side"], [0, 150, 250, 350, 10_000],
                       labels=["<150 px", "150-249 px", "250-349 px", ">=350 px"], right=False)
    error_by_size = (1 - preds.groupby(size_bins, observed=True)["correct"].mean()).round(4)
    count_by_size = preds.groupby(size_bins, observed=True).size()

    metrics = {
        "model": utils.rel(model_path),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "test_images": int(len(y_true)),
        "keras_evaluate": {k: float(v) for k, v in keras_metrics.items()},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(utils.CLASS_NAMES)
        },
        "macro_f1": float(f1.mean()),
        "confusion_matrix": {"labels": utils.CLASS_NAMES, "rows_true_cols_pred": cm.tolist()},
        "errors": int((~preds["correct"]).sum()),
        "error_rate_by_min_side": {str(k): {"error_rate": float(v), "n": int(count_by_size[k])}
                                   for k, v in error_by_size.items()},
        "mean_confidence_correct": float(preds.loc[preds.correct, "confidence"].mean()),
        "mean_confidence_errors": float(preds.loc[~preds.correct, "confidence"].mean()),
        "checkpoint_weights_match_restored": weights_match,
        "classification_report": report_txt,
    }
    utils.save_json(metrics, utils.REPORTS_DIR / "test_metrics.json")
    print("Tasa de error por lado menor:", metrics["error_rate_by_min_side"])

    # --- Figura: matriz de confusión
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            pct = 100 * cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f} %)", ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "#191919")
    ax.set_xticks([0, 1], utils.CLASS_NAMES); ax.set_yticks([0, 1], utils.CLASS_NAMES)
    ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión · test (n={len(y_true)})", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "confusion_matrix.png", dpi=110); plt.close(fig)

    # --- Figuras: ejemplos de predicciones y errores más "seguros"
    def grid(df, title, fname):
        fig, axes = plt.subplots(3, 4, figsize=(14, 12.5))
        for ax, row in zip(axes.flat, df.itertuples()):
            img = keras.utils.load_img(utils.PROCESSED_DIR / "test" / row.true / row.filename)
            ax.imshow(img)
            mark = "✓" if row.correct else "✗"
            ax.set_title(f"{row.filename}\nreal: {row.true} · pred: {row.pred} {mark}\n"
                         f"P({row.pred}) = {row.confidence:.1%}", fontsize=10)
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_linewidth(4)
                spine.set_color("#008a17" if row.correct else "#ec4647")
            ax.set_xticks([]); ax.set_yticks([])
        for ax in list(axes.flat)[len(df):]:
            ax.axis("off")
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout(h_pad=3.0)
        fig.savefig(fig_dir / fname, dpi=90, pil_kwargs={"quality": 85})  # JPEG: son fotografías
        plt.close(fig)

    grid(preds.sample(12, random_state=utils.SEED),
         "Predicciones sobre 12 imágenes aleatorias del test", "test_predictions_sample.jpg")
    errors = preds[~preds.correct].sort_values("confidence", ascending=False)
    grid(errors.head(12), "Errores con mayor confianza (test)", "test_errors_most_confident.jpg")
    print(f"accuracy={metrics['accuracy']:.4f} loss={metrics['loss']:.4f} errores={metrics['errors']}")


# ---------------------------------------------------------------------------
# Exportación e inferencia
# ---------------------------------------------------------------------------
def cmd_export(args: argparse.Namespace) -> None:
    """Guarda el mejor modelo como artefacto final .keras junto a sus metadatos."""
    import hashlib
    import json
    import platform

    import keras
    import numpy as np
    import tensorflow as tf

    model = keras.models.load_model(BEST_CHECKPOINT)
    check_model(model)
    model.save(FINAL_MODEL)

    reloaded = keras.models.load_model(FINAL_MODEL)
    check_model(reloaded)
    sample = np.random.default_rng(utils.SEED).uniform(0, 255, (4, *utils.INPUT_SHAPE)).astype("float32")
    same = np.allclose(model.predict(sample, verbose=0), reloaded.predict(sample, verbose=0), atol=1e-6)
    assert same, "El modelo recargado no reproduce las predicciones"

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    test_metrics = read_json(utils.REPORTS_DIR / "test_metrics.json")
    if test_metrics:
        test_metrics.pop("classification_report", None)
    metadata = {
        "model_file": FINAL_MODEL.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(FINAL_MODEL.read_bytes()).hexdigest(),
        "size_mb": round(FINAL_MODEL.stat().st_size / 1e6, 2),
        "architecture": "EfficientNetB0(include_top=False, weights=None) -> GlobalAveragePooling2D "
                        "-> Dense(128, relu) -> Dense(2, softmax)",
        "class_names": utils.CLASS_NAMES,
        "label_order": {str(i): name for i, name in enumerate(utils.CLASS_NAMES)},
        "input_shape": list(utils.INPUT_SHAPE),
        "preprocessing": {
            "color_mode": "rgb",
            "resize": "tf.image.resize bilinear a 224x224, sin recorte (crop_to_aspect_ratio=False)",
            "pixel_range": "float32 [0, 255] (EfficientNetB0 incluye Rescaling(1/255) interno)",
            "function": "src/utils.py::load_image_for_model",
        },
        "training": read_json(utils.REPORTS_DIR / "training_optimized.json"),
        "test_metrics": test_metrics,
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "keras": keras.__version__, "numpy": np.__version__},
        "split": {"seed": utils.SEED, "fractions": utils.SPLIT_FRACTIONS,
                  "index_files": "data/processed/splits/{train,val,test}.csv"},
    }
    utils.save_json(metadata, FINAL_METADATA)
    print(f"Modelo guardado en {utils.rel(FINAL_MODEL)} ({metadata['size_mb']} MB)")
    print(f"Metadatos en {utils.rel(FINAL_METADATA)} · recarga verificada: {same}")


def cmd_predict(args: argparse.Namespace) -> None:
    import json

    import keras

    model = keras.models.load_model(args.model)
    for image in args.images:
        print(json.dumps(utils.predict_image(model, image), ensure_ascii=False))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Descarga, audita y divide el dataset")
    p.add_argument("--force-audit", action="store_true", help="Repite la auditoría de imágenes")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train-baseline", help="Entrenamiento inicial sin callbacks")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="Prueba rápida con 4 batches")
    p.set_defaults(func=cmd_train_baseline)

    p = sub.add_parser("train", help="Entrenamiento con ModelCheckpoint y EarlyStopping")
    p.add_argument("--epochs", type=int, default=30, help="Máximo de épocas")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="Prueba rápida con 4 batches")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Evaluación final sobre el conjunto de test")
    p.add_argument("--model", default=str(BEST_CHECKPOINT))
    p.add_argument("--batch-size", type=int, default=32)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", help="Guarda el modelo final .keras y sus metadatos")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("predict", help="Predice la clase de una o varias imágenes")
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=str(FINAL_MODEL))
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
