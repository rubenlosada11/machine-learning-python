# Clasificador de imágenes de perros y gatos con EfficientNetB0

Proyecto *Tutorial de Clasificador de Imágenes* del itinerario **AI Engineering de 4Geeks Academy**,
construido sobre la plantilla [`machine-learning-python-template`](https://github.com/4GeeksAcademy/machine-learning-python-template).

**Objetivo:** entrenar una red neuronal convolucional (CNN) basada en **EfficientNetB0**, desde cero,
que reciba una fotografía y devuelva la probabilidad de que sea un **gato** o un **perro**.

> **Resultado real en test (3.750 imágenes nunca vistas): accuracy 0,8976 · loss 0,2545 · F1 macro 0,8975.**
> Entrenado en CPU (Intel Core Ultra 7 265U), 11 épocas, ~3,2 horas.

---

## Índice

1. [Dataset](#1-dataset)
2. [Requisitos e instalación](#2-requisitos-e-instalación)
3. [Estructura del proyecto](#3-estructura-del-proyecto)
4. [Cómo reproducir el proyecto](#4-cómo-reproducir-el-proyecto)
5. [Exploración de datos](#5-exploración-de-datos)
6. [Preparación de las imágenes](#6-preparación-de-las-imágenes)
7. [Arquitectura EfficientNetB0](#7-arquitectura-efficientnetb0)
8. [Entrenamiento y callbacks](#8-entrenamiento-y-callbacks)
9. [Evaluación y métricas obtenidas](#9-evaluación-y-métricas-obtenidas)
10. [Cargar el modelo y hacer predicciones](#10-cargar-el-modelo-y-hacer-predicciones)
11. [Pruebas](#11-pruebas)
12. [Limitaciones conocidas y posibles mejoras](#12-limitaciones-conocidas-y-posibles-mejoras)

---

## 1. Dataset

**Dogs vs Cats** (Kaggle, 2013): 25.000 fotografías JPEG de perros y gatos. La etiqueta está en
el nombre del archivo (`cat.123.jpg`, `dog.456.jpg`).

- Fuente: `https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip` (555 MB).
- Integridad: MD5 `d76aa074be975ab4e4ad94e1f862b478`, igual al publicado por el servidor.
- El ZIP incluye también `sampleSubmission.csv` (del concurso de Kaggle; no se usa) y metadatos
  de macOS (`__MACOSX/`, `.DS_Store`) que se descartan al descomprimir.

Auditoría completa (`reports/dataset_report.json`):

| Comprobación | Resultado |
|---|---|
| Imágenes | 25.000 (12.500 `cat` · 12.500 `dog`) |
| Nombres inesperados | 0 |
| Imágenes corruptas o ilegibles | 0 (todas verificadas y decodificadas con Pillow) |
| Formato / color | 100 % JPEG · 100 % RGB (3 canales) |
| Duplicados exactos (MD5) | 11 archivos en 5 grupos → **se eliminan 6** para evitar fuga de datos entre subconjuntos |
| Imágenes utilizadas | **24.994** |

**El dataset no se sube a Git** (ni el ZIP ni las imágenes): se descarga con `python src/app.py prepare`.

## 2. Requisitos e instalación

Verificado en **Windows 11 + Python 3.14.6**, solo CPU:

| Paquete | Versión |
|---|---|
| TensorFlow | 2.22.0 |
| Keras | 3.16.0 (backend TensorFlow) |
| NumPy · pandas · Pillow | 2.5.5 · 3.1.2 · 13.0.0 |
| scikit-learn · Matplotlib | 1.9.1 · 3.11.2 |
| ipykernel · nbconvert | 7.4.0 · 7.17.2 (solo para el notebook) |

```bash
# Desde la raíz del proyecto
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` contiene solo lo que usa este proyecto: se retiraron las dependencias de la
plantilla que no se necesitan (PostgreSQL, SQLAlchemy, XGBoost, OpenCV, ipyleaflet...).

**Hardware:** no hace falta GPU. TensorFlow ≥ 2.11 no usa GPU NVIDIA en Windows nativo
(haría falta WSL2), y este equipo no tiene una, por lo que todo se ejecuta en CPU. Memoria: con
batch 32 el proceso de entrenamiento llegó a 4,4 GB de RAM y dejó menos de 0,8 GB libres en el equipo
(15,4 GB en total), por eso se entrena con batch 16.

> La configuración de Codespaces (`.devcontainer/`) es la de la plantilla original (Python 3.13);
> no se ha probado en este proyecto.

## 3. Estructura del proyecto

```
machine-learning-python/
├── data/
│   ├── raw/                     # ZIP y 25.000 imágenes originales (ignorado por Git)
│   ├── interim/                 # image_metadata.csv: auditoría por imagen (ignorado)
│   └── processed/
│       ├── splits/              # train.csv · val.csv · test.csv  ← versionados
│       └── train|val|test/      # carpetas por clase con enlaces duros (ignorado)
├── models/
│   ├── dogs_vs_cats_efficientnetb0.keras   # modelo final (ignorado, 51 MB)
│   ├── dogs_vs_cats_efficientnetb0.json    # metadatos del modelo ← versionado
│   ├── baseline/                # entrenamiento de referencia (ignorado)
│   └── optimized/               # best_model.keras (checkpoint) y logs (ignorado)
├── reports/                     # métricas, historiales y figuras ← versionados
│   └── figures/
├── src/
│   ├── app.py                   # CLI: prepare, train-baseline, train, evaluate, export, predict
│   ├── utils.py                 # configuración, datos, modelo e inferencia
│   └── explore.ipynb            # exploración y análisis de resultados (ejecutado)
├── tests/test_pipeline.py       # pruebas (unittest)
└── requirements.txt
```

## 4. Cómo reproducir el proyecto

Todos los comandos se ejecutan **desde la raíz del proyecto** con el entorno virtual activado
(las rutas se resuelven a partir de la ubicación de `src/utils.py`).

```bash
python src/app.py prepare           # descarga, verifica MD5, audita, deduplica y divide (≈5 min + descarga)
python src/app.py train-baseline    # entrenamiento de referencia: 10 épocas sin callbacks (≈2,7 h en CPU)
python src/app.py train             # entrenamiento con ModelCheckpoint + EarlyStopping (≈3,2 h)
python src/app.py evaluate          # evaluación final sobre test + figuras (≈2 min)
python src/app.py export            # modelo final .keras + metadatos JSON
python src/app.py predict ruta/a/imagen.jpg
```

- `train-baseline` y `train` aceptan `--epochs`, `--batch-size` y `--smoke` (prueba rápida
  con 4 batches). `train` acepta también `--patience`.
- Los entrenamientos usan `BackupAndRestore`: si se interrumpen, al relanzar el mismo comando
  continúan desde la última época completada.
- El notebook se reejecuta con:
  `python -m jupyter nbconvert --to notebook --execute --inplace src/explore.ipynb`.

**Reproducibilidad:** semilla 42 para la división (`train_test_split`) y para TensorFlow/Keras
(`keras.utils.set_random_seed`). En este equipo, dos entrenamientos independientes produjeron
**métricas idénticas** en las 10 primeras épocas. En otro hardware (otra CPU, GPU) pueden aparecer
pequeñas diferencias numéricas.

## 5. Exploración de datos

Detalle completo en [`src/explore.ipynb`](src/explore.ipynb).

| Primeras 9 imágenes de perros | Primeras 9 imágenes de gatos |
|---|---|
| ![perros](reports/figures/first_9_dogs.jpg) | ![gatos](reports/figures/first_9_cats.jpg) |

- Resoluciones muy variables: lados desde 32 px hasta 1.050 px; ancho medio 404 px y alto medio
  361 px. El lado mayor está entre 495 y 500 px en el 57 % de las fotos.
- Proporción ancho/alto concentrada en 4:3 horizontal (1,33) y 3:4 vertical, con casos extremos
  (hasta 5,9:1).
- Perros y gatos tienen distribuciones de tamaño casi iguales, así que la resolución no delata la clase.
- Hay ruido: fotos con perro y gato juntos (`dog.7.jpg`) y una imagen «No Photo Available»
  etiquetada como perro (`dog.8898.jpg`).

![resoluciones](reports/figures/resolution_distribution.png)

## 6. Preparación de las imágenes

**Tamaño 224 × 224 × 3.** El README de 4Geeks menciona 200 × 200, pero la arquitectura exigida
define `input_shape=(224, 224, 3)`, que además es la resolución nativa de EfficientNetB0. Se adopta
**224 × 224 en todo el pipeline** (entrenamiento e inferencia) para evitar incompatibilidades.

| Decisión | Implementación |
|---|---|
| División | 70 / 15 / 15 **estratificada** por clase, semilla 42 → train 17.495 · val 3.749 · test 3.750 |
| Sin fuga de datos | Ningún archivo ni hash MD5 compartido entre subconjuntos (comprobado) |
| Sin duplicar imágenes | `data/processed/<split>/<clase>/` con **enlaces duros** (mismos bytes en disco que `data/raw/`) |
| Carga | `keras.utils.image_dataset_from_directory`: lectura **por batches desde disco** con `prefetch` |
| Redimensionado | `tf.image.resize` **bilineal**, sin recorte: se deforma algo la proporción, pero no se pierde ninguna parte de la foto |
| Color | RGB, 3 canales |
| Rango de valores | `float32` en [0, 255]. **No se divide entre 255**: EfficientNetB0 de Keras incluye `Rescaling(1/255)` en su interior |
| Etiquetas | one-hot (`label_mode="categorical"`), orden fijo `["cat", "dog"]` → cat = 0, dog = 1 |
| Barajado | Solo `train` (se rebaraja en cada época); `val` y `test` mantienen el orden de `file_paths` |

Las 25.000 imágenes en `float32` a 224×224×3 ocuparían ~15 GB de RAM; con el pipeline por
batches solo hay unos pocos lotes en memoria (un batch de 16 ocupa ~10 MB).

## 7. Arquitectura EfficientNetB0

```python
model = Sequential()
model.add(Input(shape=(224, 224, 3)))
model.add(EfficientNetB0(include_top=False, weights=None, input_shape=(224, 224, 3)))
model.add(GlobalAveragePooling2D())
model.add(Dense(units=128, activation="relu"))
model.add(Dense(units=2, activation="softmax"))
model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=[accuracy, precision, recall])
```

| Capa | Salida | Parámetros |
|---|---|---|
| EfficientNetB0 (237 capas internas) | (None, 7, 7, 1280) | 4.049.571 |
| GlobalAveragePooling2D | (None, 1280) | 0 |
| Dense 128 ReLU | (None, 128) | 163.968 |
| Dense 2 Softmax | (None, 2) | 258 |
| **Total** | | **4.213.797** (4.171.774 entrenables · 42.023 no entrenables) |

- `weights=None`: la red **se entrena desde cero**, sin pesos preentrenados (requisito del ejercicio).
- Los 42.023 parámetros no entrenables son las medias y varianzas móviles de `BatchNormalization`.
- `categorical_crossentropy` porque las etiquetas son one-hot. Con etiquetas enteras habría que
  usar `sparse_categorical_crossentropy`.

## 8. Entrenamiento y callbacks

Batch 16 (igual de rápido que 32 en esta CPU, unas 22 img/s, y con menor consumo de memoria), Adam con
lr = 0,001, `model.fit()` (no el obsoleto `fit_generator`). El conjunto de **test no se usa** en
ninguna fase de entrenamiento ni de selección.

**Entrenamiento de referencia (sin callbacks, 10 épocas):** aprendizaje sano hasta la época 6
(mejor `val_loss` = 0,2545). Después, **sobreajuste**: la pérdida de entrenamiento sigue bajando
(0,22 → 0,11) mientras la de validación sube (→ 0,342). El modelo que queda al final es el de la
época 10, peor que el de la 6.

**Entrenamiento optimizado:**

| Callback | Configuración |
|---|---|
| `ModelCheckpoint` | `monitor="val_loss"`, `save_best_only=True` → `models/optimized/best_model.keras` |
| `EarlyStopping` | `monitor="val_loss"`, `patience=5`, `restore_best_weights=True` |

![selección por callbacks](reports/figures/callbacks_selection.png)

| | Referencia | Optimizado |
|---|---|---|
| Épocas ejecutadas | 10 | 11 de 30 (EarlyStopping) |
| Época del modelo guardado | 10 (última) | **6 (mejor val_loss)** |
| `val_loss` del modelo guardado | 0,3416 | **0,2545** |
| `val_accuracy` del modelo guardado | 0,9002 | 0,8997 |
| Tiempo de entrenamiento | 2,71 h | 3,24 h |

`ModelCheckpoint` guardó el modelo en las épocas 1, 3, 4 y 6 y no lo sobrescribió después.
`EarlyStopping` paró tras 5 épocas sin mejora y restauró la época 6. Los pesos del checkpoint y los
restaurados son idénticos (diferencia máxima 0,0). La mejora está en la pérdida (−25 %), es decir,
en unas probabilidades menos sobreconfiadas; la accuracy de validación es prácticamente la misma.

## 9. Evaluación y métricas obtenidas

Evaluación **única** del mejor checkpoint sobre el conjunto de test (`reports/test_metrics.json`):

| Clase | Precision | Recall | F1-score | Imágenes |
|---|---|---|---|---|
| cat | 0,9172 | 0,8741 | 0,8951 | 1.875 |
| dog | 0,8798 | 0,9211 | 0,8999 | 1.875 |
| **Global** | | | **accuracy 0,8976** · loss 0,2545 | 3.750 |

![matriz de confusión](reports/figures/confusion_matrix.png)

- **Precision:** de las imágenes que el modelo llama «perro», el 88,0 % lo son.
  **Recall:** de los perros reales, detecta el 92,1 %.
- **Matriz de confusión:** 384 errores. Domina **gato → perro (236)** frente a perro → gato (148):
  el modelo tiene un sesgo hacia *dog*.
- Test (0,8976) ≈ validación (0,8997): la estimación es honesta.
- **Errores más frecuentes:** gatitos, gatos tricolor o siameses, gatos en jaulas o en brazos de
  personas, fotos con varios animales e imágenes pequeñas (error del 13,9 % con lado menor < 150 px,
  sobre solo 137 imágenes).
- **Sobreconfianza:** 107 errores tienen confianza > 0,9. Por encima de 0,99 de confianza el modelo
  acierta el 98,9 %; entre 0,5 y 0,6 acierta el 49 %.

![errores](reports/figures/test_errors_most_confident.jpg)

## 10. Cargar el modelo y hacer predicciones

`python src/app.py export` guarda el mejor modelo en `models/dogs_vs_cats_efficientnetb0.keras`
(formato Keras 3, 51 MB) y `models/dogs_vs_cats_efficientnetb0.json` con las clases, el orden de
etiquetas, el tamaño de entrada, el preprocesamiento, las versiones, el hash SHA-256 y las métricas.
El `.keras` no se sube a GitHub: se regenera con los comandos de la sección 4.

**Desde la línea de comandos:**

```bash
python src/app.py predict data/processed/test/dog/dog.11694.jpg
# {"image": "...", "predicted_class": "dog", "confidence": 0.9162,
#  "probabilities": {"cat": 0.0838, "dog": 0.9162}}
```

**Desde Python** (con `src/` en el `sys.path`):

```python
import keras
import utils

model = keras.models.load_model("models/dogs_vs_cats_efficientnetb0.keras")
result = utils.predict_image(model, "mi_foto.jpg")
print(result["predicted_class"], result["probabilities"])   # p. ej. dog {'cat': 0.08, 'dog': 0.92}
```

`utils.predict_image` aplica **exactamente** el preprocesamiento del entrenamiento (decodificación
RGB y `tf.image.resize` bilineal de TensorFlow a 224×224, valores 0-255). Se comprobó que sus
predicciones coinciden con las del pipeline por batches. La salida son dos probabilidades que suman
1, en el orden `[cat, dog]`.

## 11. Pruebas

```bash
python -m unittest discover -s tests -v
```

12 pruebas (todas superadas, ~26 s): imports y configuración; tamaños, estratificación y ausencia
de solapamiento de la división; etiquetas coherentes con los nombres de archivo; reproducibilidad
del split; forma, tipo y rango de un batch; preprocesamiento de inferencia idéntico al de
entrenamiento; arquitectura y número de parámetros; forward pass; guardado y carga; predicción
individual con el modelo entrenado. Las pruebas que necesitan el dataset o el modelo se omiten si
todavía no se han generado.

## 12. Limitaciones conocidas y posibles mejoras

1. **Entrenado desde cero** (`weights=None`, requisito del ejercicio): ~90 % de accuracy. Con
   transfer learning (pesos de ImageNet) la misma arquitectura suele superar el 97 %; **no se ha
   probado en este proyecto**.
2. **Sobreajuste** a partir de la época 6: sin *data augmentation* ni regularización adicional.
   Posibles mejoras: `RandomFlip`/`RandomRotation`/`RandomZoom`, `Dropout` antes de la capa densa
   y `ReduceLROnPlateau`. Cualquier cambio debe compararse por validación, manteniendo el test
   para la evaluación final.
3. **Sesgo hacia *dog*** y **probabilidades sobreconfiadas**: no deben leerse como certeza.
4. **Mundo cerrado:** ante cualquier imagen que no sea un perro o un gato, el modelo responderá
   igualmente una de las dos clases.
5. **Ruido en el dataset** (imágenes sin animal, varias especies en la misma foto), que limita la
   accuracy alcanzable.
6. **Coste en CPU:** unos 16 minutos por época; 11 épocas ≈ 3,2 horas.
