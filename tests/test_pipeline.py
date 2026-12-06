"""Pruebas del pipeline (sin entrenamiento completo).

Ejecutar desde la raíz del proyecto:

    python -m unittest discover -s tests -v

Las pruebas que necesitan el dataset o el modelo entrenado se omiten (skip)
si esos artefactos todavía no se han generado.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import utils  # noqa: E402

HAS_DATA = (utils.SPLITS_DIR / "test.csv").exists() and (utils.PROCESSED_DIR / "test").exists()
FINAL_MODEL = utils.MODELS_DIR / "dogs_vs_cats_efficientnetb0.keras"


class TestImports(unittest.TestCase):
    def test_imports(self):
        import keras
        import matplotlib  # noqa: F401
        import sklearn  # noqa: F401
        import tensorflow as tf

        import app  # noqa: F401  (el CLI se importa sin efectos secundarios)

        self.assertEqual(keras.backend.backend(), "tensorflow")
        self.assertTrue(tf.__version__.startswith("2."))

    def test_config(self):
        self.assertEqual(utils.INPUT_SHAPE, (224, 224, 3))
        self.assertEqual(utils.CLASS_NAMES, ["cat", "dog"])
        self.assertAlmostEqual(sum(utils.SPLIT_FRACTIONS.values()), 1.0)


@unittest.skipUnless(HAS_DATA, "Ejecuta antes: python src/app.py prepare")
class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = utils.load_splits()

    def test_split_sizes_and_stratification(self):
        sizes = {k: len(v) for k, v in self.splits.items()}
        total = sum(sizes.values())
        for name, frac in utils.SPLIT_FRACTIONS.items():
            self.assertAlmostEqual(sizes[name] / total, frac, delta=0.005)
            dog_share = (self.splits[name]["label"] == "dog").mean()
            self.assertAlmostEqual(dog_share, 0.5, delta=0.005)

    def test_no_overlap_between_splits(self):
        sets = {k: set(v["filename"]) for k, v in self.splits.items()}
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["val"] & sets["test"])

    def test_labels_match_filenames(self):
        for df in self.splits.values():
            prefixes = df["filename"].str.split(".").str[0]
            self.assertTrue((prefixes == df["label"]).all())

    def test_split_is_reproducible(self):
        import pandas as pd

        meta = pd.read_csv(utils.INTERIM_DIR / "image_metadata.csv")
        again = utils.make_splits(meta)
        for name in utils.SPLIT_FRACTIONS:
            self.assertTrue(again[name].equals(self.splits[name]))

    def test_dataset_batch(self):
        ds = utils.load_datasets(batch_size=8)["val"]
        x, y = next(iter(ds))
        self.assertEqual(tuple(x.shape), (8, 224, 224, 3))
        self.assertEqual(tuple(y.shape), (8, 2))
        self.assertEqual(x.dtype.name, "float32")
        self.assertGreaterEqual(float(np.min(x)), 0.0)
        self.assertLessEqual(float(np.max(x)), 255.0)
        # One-hot coherente con la carpeta de cada archivo (val no se baraja)
        folders = [Path(p).parent.name for p in ds.file_paths[:8]]
        self.assertEqual([utils.CLASS_NAMES[i] for i in y.numpy().argmax(axis=1)], folders)

    def test_inference_preprocessing_matches_training_pipeline(self):
        ds = utils.load_datasets(batch_size=4)["test"]
        x, _ = next(iter(ds))
        for i, path in enumerate(ds.file_paths[:4]):
            single = utils.load_image_for_model(path)
            self.assertEqual(single.shape, (1, 224, 224, 3))
            np.testing.assert_allclose(single[0], x.numpy()[i], atol=1e-4)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = utils.build_model()

    def test_architecture(self):
        layers = [type(layer).__name__ for layer in self.model.layers]
        self.assertEqual(layers, ["Functional", "GlobalAveragePooling2D", "Dense", "Dense"])
        self.assertEqual(self.model.input_shape, (None, 224, 224, 3))
        self.assertEqual(self.model.output_shape, (None, 2))
        self.assertEqual(self.model.count_params(), 4_213_797)

    def test_forward_pass_returns_probabilities(self):
        x = np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype("float32")
        probs = self.model.predict(x, verbose=0)
        self.assertEqual(probs.shape, (2, 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_save_and_load(self):
        import keras

        x = np.random.default_rng(1).uniform(0, 255, (1, 224, 224, 3)).astype("float32")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.keras"
            self.model.save(path)
            loaded = keras.models.load_model(path)
            np.testing.assert_allclose(self.model.predict(x, verbose=0),
                                       loaded.predict(x, verbose=0), atol=1e-6)


@unittest.skipUnless(FINAL_MODEL.exists() and HAS_DATA, "Ejecuta antes: train, evaluate y export")
class TestTrainedModelPrediction(unittest.TestCase):
    def test_predict_single_images(self):
        import keras

        model = keras.models.load_model(FINAL_MODEL)
        for label in utils.CLASS_NAMES:
            image = sorted((utils.PROCESSED_DIR / "test" / label).glob("*.jpg"))[0]
            result = utils.predict_image(model, image)
            self.assertEqual(set(result["probabilities"]), set(utils.CLASS_NAMES))
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
            self.assertIn(result["predicted_class"], utils.CLASS_NAMES)
            self.assertEqual(result["confidence"], max(result["probabilities"].values()))


if __name__ == "__main__":
    unittest.main()
