# AutoML Harness — Harnés de Entrenamiento & AutoML Framework

Herramienta visual de AutoML: el usuario sube un dataset (CSV tabular o ZIP de imágenes por
carpetas), elige la variable a predecir y ajusta hiperparámetros. El sistema preprocesa **sin
data leakage**, construye una red neuronal en PyTorch (MLP o CNN), la entrena con
retropropagación y **Early Stopping**, y muestra curvas en vivo, métricas sobre un **Test Set
aislado** y predicciones. La pestaña **AutoML** busca los hiperparámetros sola, eligiendo solo con
Validation.

## Estado

| Módulo | Archivo | Responsable | Estado |
|---|---|---|---|
| Data Pipeline & Preprocessing | `data_manager.py` | Integrante 1 | ✅ listo + pruebas |
| Core Engine & Backprop | `trainer_engine.py` | Integrante 2 | listo: MLP, CNN, early stopping y checkpoint |
| UI, métricas, Docker y benchmarks | `app.py`, `metrics.py`, `presets.py`, `scripts/benchmark.py`, `Dockerfile` | Integrante 3 | ✅ listo + pruebas |
| Búsqueda de hiperparámetros (AutoML) | `busqueda.py`, `scripts/busqueda_hparams.py` | — | ✅ listo + pruebas |
| Intake (revisión LLM local) | `intake/` | compartido (no toca `prepare_*`) | ✅ CSV/ZIP y otros; Qwen/Ollama o mock |

**Coordinación:** `intake/` se cablea solo desde `app.py`. No modifica `data_manager.prepare_*` ni la
unificación de pesos de clase. Revisad `intake/context.json` como equipo.

Para probar solo el motor, sin la interfaz:

```bash
python scripts/probar_motor.py
python scripts/probar_motor.py --dataset "Wine Quality (tinto)"
python scripts/probar_motor.py --dataset "MNIST (2000 imágenes)" --epochs 2
```

## Puesta en marcha

### Docker (reproducible)

```bash
docker compose up --build        # http://localhost:7860
```

La imagen fija la versión de Python, instala torch CPU y dependencias con versiones exactas,
copia los datasets (la app no descarga nada) y **corre las pruebas durante el build**. La app
corre con un usuario sin privilegios (UID 1000) y tiene `HEALTHCHECK`.

### Local

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-dev.txt
source .venv/bin/activate
python app.py                    # http://127.0.0.1:7860
python -m pytest                 # pruebas
python scripts/benchmark.py --seeds 1 2 3          # benchmarks: media ± desviación en 3 semillas
python scripts/busqueda_hparams.py --dataset Iris   # búsqueda aleatoria de hiperparámetros
```

Las pruebas también corren en GitHub Actions (`.github/workflows/pruebas.yml`) en cada push a
`main` y en cada pull request, junto con el build de la imagen Docker.

## Arquitectura

```
upload ─► intake/ (revisa TODO: csv/zip/xlsx/…) ─► data_manager ─► trainer_engine ─► app
          (Ollama qwen2.5:1.5b o mock)              (Integrante 1)   (Integrante 2)
```

### 0. Intake (`intake/`)

Revisa **todos** los uploads (incluidos CSV/ZIP nativos). Traduce formatos no nativos; propone
ediciones de un catálogo fijo y solo las aplica tras confirmación en la UI. LLM local vía Ollama
(`qwen2.5:1.5b`); `INTAKE_LLM_PROVIDER=mock` en CI/Docker.

```bash
ollama pull qwen2.5:1.5b   # opcional
export INTAKE_LLM_PROVIDER=ollama   # o mock
python app.py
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
- **Limpieza robusta** (todo se decide con Train): una columna de texto con ≥90 % de valores
  numéricos se trata como numérica (lo no convertible pasa a nulo y se imputa); se descartan IDs
  numéricos consecutivos o llamados `id`/`index` y texto con ≥90 % de valores únicos; las columnas
  de fecha (`aaaa-mm-dd`, `dd/mm/aaaa`) se expanden a año, mes y día de la semana.
- **Partición estratificada también en regresión** (por cuantiles del objetivo) y Val/Test con
  tamaños equilibrados. Se eliminan las filas con las mismas features y etiquetas distintas
  (`drop_conflicting_duplicates`, solo clasificación).
- **Opcional**: `clip_outliers=(1, 99)` recorta las numéricas a esos percentiles de Train.
- **Desbalance**: `bundle.class_weights` (calculados solo con Train, para
  `nn.CrossEntropyLoss(weight=...)`), distribución de clases por partición y una lista `avisos`
  en el reporte (clases con pocos ejemplos en Val/Test, desbalance, valores inválidos, conflictos).
- `DataBundle` entrega arreglos `float32`, `input_shape`, `n_outputs`, `class_names`,
  `class_weights`, `dataloaders(batch_size)`, filas/imágenes crudas de Test para la UI y un reporte
  con las comprobaciones de leakage.

### 2. Motor de entrenamiento (`trainer_engine.py`)

Contrato fijo (firmas y formato de checkpoint documentados en el archivo): `TrainConfig`,
`EpochLog`, `TrainResult`, `build_model`, `train`, `predict`, `load_checkpoint`. `train` recibe
callbacks `on_epoch_end` (curvas en vivo) y `should_stop` (botón *Detener*).

Mejoras opcionales de `TrainConfig` (apagadas por defecto: sin activarlas, el motor entrena igual
que antes; un checkpoint viejo se sigue cargando):

| Opción | Qué hace | Cuándo ayuda |
|---|---|---|
| `batch_norm` | BatchNorm tras cada capa lineal/convolucional | redes más profundas, imágenes |
| `lr_scheduler="plateau"` | divide el learning rate entre 2 si `val_loss` se estanca | entrenamientos largos |
| `grad_clip` | recorta la norma del gradiente | learning rates altos, pérdidas que se disparan |
| `class_weights` | pesa la pérdida con `bundle.class_weights` (inverso de la frecuencia en Train, del Data Manager) | clases desbalanceadas |
| `augment` | desplazamientos (±10 %) y rotaciones (±10°) de las imágenes de **Train** | pocos ejemplos por clase |

Comparación en Test con 3 semillas (partición + inicialización):

| Dataset | Motor base | Con mejoras | Mejoras usadas |
|---|---|---|---|
| MNIST (2000) | accuracy 0.950 ± 0.004 | **0.978 ± 0.002** | augment + batch_norm + plateau |
| Iris | accuracy 0.933 ± 0.000 | 0.933 ± 0.000 | batch_norm + plateau (sin ganancia) |
| Wine Quality | RMSE 0.620 ± 0.010 | 0.622 ± 0.012 | batch_norm + plateau (sin ganancia) |

Por eso solo el preset de MNIST las activa.

### 2b. AutoML: búsqueda de hiperparámetros (`busqueda.py`)

Búsqueda aleatoria sobre learning rate (escala log), batch, capas, dropout, L2, BatchNorm y
scheduler. Cada intento entrena con Early Stopping y se califica con su **mejor pérdida de
Validation**; gana la menor. **Test no participa en la elección**: se evalúa una sola vez con el
ganador, igual que en un entrenamiento manual.

### 3. UI, métricas y benchmarks

- **Pestañas**: 1 Datos (vista previa, objetivo, tarea, columnas a excluir, opciones de
  preprocesamiento, reporte y los `avisos` del Data Manager) → 2 Entrenamiento (hiperparámetros,
  mejoras opcionales, curva Train vs Val en vivo) → AutoML (búsqueda con tabla de intentos en
  vivo; el ganador se carga en la pestaña 2) → 3 Evaluación en Test (métricas, matriz de confusión,
  métricas por clase o predicho vs real, descarga del `.pt`, exportación JSON + CSV) →
  4 Inferencia (ejemplos de Test, fila tabular escrita a mano e imagen propia) → Benchmarks
  (historial de corridas de la sesión y benchmarks de referencia).
- **Métricas** (`metrics.py`, NumPy puro): accuracy, precisión/recall/F1 macro y por clase,
  matriz de confusión, AUC ROC macro uno-contra-resto y accuracy top-3 (con 5 clases o más);
  MAE, RMSE, R², error mediano y sesgo en unidades originales.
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
├── busqueda.py             # búsqueda aleatoria de hiperparámetros (AutoML)
├── datasets/               # Iris, Wine Quality, MNIST subset
├── scripts/                # prepare_datasets.py, benchmark.py, busqueda_hparams.py, probar_motor.py
├── tests/                  # pytest + doble de prueba del motor
├── checkpoints/            # .pt generados (ignorados por git)
├── resultados/             # benchmarks.json / benchmarks.md
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```
