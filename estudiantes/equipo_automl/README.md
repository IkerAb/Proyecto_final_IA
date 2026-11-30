# AutoML Harness — Harnés de Entrenamiento & AutoML Framework

Herramienta visual de AutoML: el usuario sube un dataset (CSV tabular o ZIP de imágenes por
carpetas), elige la variable a predecir y ajusta hiperparámetros. El sistema preprocesa **sin
data leakage**, construye una red neuronal en PyTorch (MLP o CNN), la entrena con
retropropagación y **Early Stopping**, y muestra curvas en vivo, métricas sobre un **Test Set
aislado** y predicciones.

## Estado

| Módulo | Archivo | Responsable | Estado |
|---|---|---|---|
| Data Pipeline & Preprocessing | `data_manager.py` | Integrante 1 | ✅ listo + pruebas |
| Core Engine & Backprop | `trainer_engine.py` | Integrante 2 | ⏳ contrato definido, falta implementar |
| UI, métricas, Docker y benchmarks | `app.py`, `metrics.py`, `presets.py`, `scripts/benchmark.py`, `Dockerfile` | Integrante 3 | ✅ listo + pruebas |

Mientras el motor real no existe, la app muestra un aviso al pulsar **Entrenar**. Para probar la
UI de punta a punta se puede usar el doble de prueba `tests/fake_engine.py` (modelo lineal
mínimo, **no** es el motor del proyecto):

```bash
AUTOML_ENGINE=tests.fake_engine python app.py
```

## Puesta en marcha

### Docker (reproducible)

```bash
docker compose up --build        # http://localhost:7860
```

La imagen fija la versión de Python, instala torch CPU y dependencias con versiones exactas,
copia los datasets (la app no descarga nada) y **corre las pruebas durante el build**.

### Local

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-dev.txt
source .venv/bin/activate
python app.py                    # http://127.0.0.1:7860
python -m pytest                 # pruebas
python scripts/benchmark.py      # benchmarks (requiere el motor del Integrante 2)
```

## Arquitectura

```
CSV / ZIP ──► data_manager ──► DataBundle ──► trainer_engine ──► TrainResult ──► metrics ──► app (Gradio)
             (Integrante 1)   X/y train,val,   (Integrante 2)    mejor modelo    (Test)     (Integrante 3)
                              test + preproc.                    + checkpoint .pt
```

### 1. Data Manager (`data_manager.py`)

- **Parser**: CSV con detección de separador (`, ; tab |`), codificación y encabezado; tokens de
  nulo comunes (`?`, `NA`, `null`…). Imágenes desde carpeta o ZIP `<clase>/<imagen>` (con
  protección contra *zip slip*), escala de grises o RGB y tamaño configurable.
- **Limpieza** (por fila, antes de partir): quita filas sin objetivo y duplicados exactos.
- **Partición** 80/10/10 reproducible por semilla, **estratificada** en clasificación.
- **Preprocesamiento ajustado solo con Train**: descarte de columnas constantes, tipo ID o con
  >50 % nulos; imputación por mediana/moda; one-hot (≤10 categorías) u ordinal (más categorías u
  orden explícito); estandarización o min-max; estandarización del objetivo en regresión;
  normalización por canal en imágenes.
- `DataBundle` entrega arreglos `float32`, `input_shape`, `n_outputs`, `class_names`,
  `dataloaders(batch_size)`, filas/imágenes crudas de Test para la UI y un reporte con las
  comprobaciones de leakage.

### 2. Motor de entrenamiento (`trainer_engine.py`)

Contrato fijo (firmas y formato de checkpoint documentados en el archivo): `TrainConfig`,
`EpochLog`, `TrainResult`, `build_model`, `train`, `predict`, `load_checkpoint`. `train` recibe
callbacks `on_epoch_end` (curvas en vivo) y `should_stop` (botón *Detener*).

### 3. UI, métricas y benchmarks

- **Pestañas**: 1 Datos (vista previa, objetivo, tarea, columnas a excluir, opciones de
  preprocesamiento, reporte) → 2 Entrenamiento (hiperparámetros, curva Train vs Val en vivo) →
  3 Evaluación en Test (métricas, matriz de confusión, métricas por clase o predicho vs real,
  descarga del `.pt`) → 4 Inferencia (ejemplos de Test con probabilidades e imagen propia) →
  Benchmarks (historial de corridas de la sesión y benchmarks de referencia).
- **Métricas** (`metrics.py`, NumPy puro): accuracy, precisión/recall/F1 macro y por clase,
  matriz de confusión; MAE, RMSE y R² en unidades originales.
- **Presets** por dataset (`presets.py`) compartidos por la app y `scripts/benchmark.py`.

## Rigor contra data leakage

1. La partición ocurre **antes** de calcular cualquier estadístico.
2. Medianas, modas, categorías, medias/desviaciones (features, objetivo y píxeles) se ajustan con
   Train y se aplican sin cambios a Val/Test. Categorías no vistas → vector de ceros.
3. Los duplicados exactos se eliminan antes de partir (evita que una fila de Test esté también en
   Train; Wine Quality tiene 240).
4. Val solo guía el Early Stopping; Test se evalúa **una vez** con el mejor checkpoint.
5. Pruebas automáticas: `tests/test_data_manager.py` verifica, entre otras cosas, que alterar
   filas de Test no cambia el preprocesador.

## Datasets incluidos (`datasets/`)

| Dataset | Tipo | Tamaño | Tarea sugerida |
|---|---|---|---|
| Iris | CSV | 150 × 5 | clasificación (3 clases) |
| Wine Quality (tinto) | CSV `;` | 1599 × 12 | regresión (o clasificación 3–8) |
| MNIST (subconjunto) | PNG 28×28 | 2000 (200 por dígito) | clasificación (10 clases) |

Regenerables con `python scripts/prepare_datasets.py` (único paso con Internet).

## Estructura

```
estudiantes/equipo_automl/
├── app.py                  # UI Gradio (Integrante 3)
├── data_manager.py         # pipeline de datos (Integrante 1)
├── trainer_engine.py       # motor PyTorch (Integrante 2)
├── metrics.py, presets.py  # métricas y presets (Integrante 3)
├── datasets/               # Iris, Wine Quality, MNIST subset
├── scripts/                # prepare_datasets.py, benchmark.py
├── tests/                  # pytest + doble de prueba del motor
├── checkpoints/            # .pt generados (ignorados por git)
├── resultados/             # benchmarks.json / benchmarks.md
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```
