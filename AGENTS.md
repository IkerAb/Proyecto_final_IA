# AGENTS.md

Guía para agentes que trabajen en este repo. Describe el árbol tal como está en la rama integrada.
Si una sección dice **Pendiente**, el código no lo deja cerrado: no lo completes inventando.

## Qué es

AutoML Harness: una app Gradio para subir un dataset (CSV tabular, Excel, texto tabular, JSON/L o
ZIP/TAR/carpeta de imágenes `<clase>/<imagen>`), revisarlo y limpiarlo con asistente/intake local,
preprocesarlo sin data leakage, entrenar un MLP o una CNN en PyTorch, buscar hiperparámetros con
Auto-Train (Successive Halving / búsqueda aleatoria), evaluar un Test Set aislado y empaquetar la
red entrenada (`.zip`) para inferencia, simulación *"¿qué pasaría si?"* y preguntas en lenguaje
natural. El código del producto está en `estudiantes/equipo_automl/`.

Flujo principal en `app.py` y `scripts/smoke_pipeline_hoy.py`:

```
upload → intake/ → (asistente/ perfil + receta) → data_manager.prepare_*
       → trainer_engine.train (o busqueda.auto_train)
       → metrics.evaluate_test → uso_red/ (paquete .zip, Predictor, preguntas_red)
```

Test **nunca** participa en el entrenamiento, en el Early Stopping ni en la búsqueda AutoML.

## Stack (versiones fijadas en el repo)

Python **3.11**. CI pide `python-version: "3.11"`. La imagen es `python:3.11.11-slim`.

Dependencias de runtime, en `estudiantes/equipo_automl/requirements.txt`:

| Paquete | Versión |
|---|---|
| torch | 2.5.1 |
| numpy | 2.2.6 |
| pandas | 2.2.3 |
| polars | 2.2.0 |
| pillow | 11.3.0 |
| gradio | 5.50.0 |
| pydantic | 2.10.6 |
| openpyxl | 3.1.5 |

Dev, en `estudiantes/equipo_automl/requirements-dev.txt`: lo anterior más `pytest==8.3.4`.

`torch` se instala **antes** y desde el índice CPU (`https://download.pytorch.org/whl/cpu`), tanto en
el `Dockerfile` como en `.github/workflows/pruebas.yml`.

No hay `pyproject.toml`, `setup.cfg`, ruff, black, mypy ni pre-commit.
**Pendiente:** si el equipo quiere un linter o un formateador, no está elegido.

## Dónde vive cada cosa

```
AGENTS.md, README.md
.github/workflows/pruebas.yml             # pytest + docker build
.cursor/skills/verify-automl-harness/     # skill de Cursor (copia local en .agents/ ignorada)

estudiantes/equipo_automl/
  app.py                  # UI Gradio (6 pestañas + barra lateral de chat)
  data_manager.py         # parseo, partición, preprocesado, DataBundle
  trainer_engine.py       # MLP/CNN, train, predict, checkpoints
  metrics.py              # métricas en NumPy puro
  presets.py              # hiperparámetros por dataset y load_engine()
  busqueda.py             # Auto-Train: Successive Halving, random search, sensibilidad
  intake/                 # revisión de upload, lectura Polars/texto y traducción a CSV/ZIP
  enriquecimiento/        # capa web opcional (diagnóstico de relevancia, fetch/parse, verificación)
  asistente/              # perfil de datos, recetas, chat lateral, entrenamiento y preguntas a la red
  uso_red/                # paquete .zip (modelo + ficha), Predictor con avisos y UI pestaña 4
  datasets/               # CSV e imágenes que la app no descarga
  scripts/                # CLI de prueba, auto_tune, benchmarks y experimentos
  tests/                  # pytest (incluye tests/fake_engine.py)
  checkpoints/            # .pt generados; git los ignora
  resultados/             # JSON/MD de experimentos y benchmarks
  Dockerfile, docker-compose.yml, pytest.ini
  requirements.txt, requirements-dev.txt
```

`pytest.ini` está en `estudiantes/equipo_automl/` (`testpaths = tests`, `pythonpath = .`).
No hay paquete instalable: los módulos se importan por nombre (`import data_manager`) con ese
directorio en el path.

### UI (`app.py`)

Pestañas:

1. `1 · Datos` (carga, intake, asistente de limpieza y preparación 80/10/10)
2. `2 · Entrenamiento` (curvas Train vs Val en vivo)
3. `AutoML · búsqueda` (Auto-Train con Successive Halving + prioridad del chat, o búsqueda aleatoria)
4. `3 · Evaluación en Test` (métricas, matriz de confusión / scatter, `.pt`, export JSON/CSV)
5. `4 · Inferencia` (ejemplos de Test + `uso_red/` + caja *Pregúntale a tu modelo*)
6. `Benchmarks` (historial de sesión + `resultados/benchmarks.md`)

Más barra lateral `Asistente` (`asistente/chat.py`) con contexto de sesión y propuestas confirmables
(`elegir_objetivo`, `elegir_tarea`, `excluir_columnas`, `fijar_prioridad`).

### Datasets

En el dropdown (`data_manager.BUILTIN_DATASETS`): `Iris`, `Wine Quality (tinto)` y `MNIST (2000 imágenes)`.
CSVs extra en `datasets/` (`adult/`, `car_evaluation/`, `student_dropout/`, `air_quality/`,
`credit_default/`, `student_performance/`) usados por scripts de benchmark y experimentos.
`scripts/prepare_datasets.py` regenera solo Iris, Wine y MNIST (único script que usa Internet).

### Intake y Asistente (LLM local)

- Config en `intake/context.json`: modelo `qwen2.5:7b` vía Ollama (`http://127.0.0.1:11434`) o `mock`.
- `INTAKE_LLM_PROVIDER` selecciona proveedor (`ollama` por defecto en `context.json`; Docker fuerza `mock`).
  En `pytest`, si no está definida, `resolve_provider()` devuelve `mock`.
- `intake/` importa únicamente utilidades auxiliares de `data_manager` (`list_image_folder`, `extract_zip`),
  nunca `prepare_tabular`, `prepare_images` ni `prepare_dataset`.
- `asistente/` y `uso_red/` usan Qwen bajo esquemas JSON cerrados y verificación numérica en código,
  con fallback determinista por reglas cuando Ollama no está disponible.

### Scripts principales

Correrlos desde `estudiantes/equipo_automl/`:

| Comando | Para qué |
|---|---|
| `python scripts/probar_motor.py` | entrena un builtin sin Gradio (`--dataset`, `--epochs`) |
| `python scripts/probar_csv.py <csv> --target ... --task ...` | prueba un CSV no builtin |
| `python scripts/probar_casos.py` | probes del motor; sale 1 si falla |
| `python scripts/smoke_pipeline_hoy.py` | smoke E2E: intake → prepare → train → eval → infer → búsqueda |
| `python scripts/enriquecer_csv.py --csv ...` | diagnóstico/enriquecimiento web opcional con verificación de relevancia |
| `python scripts/benchmark.py --seeds 1 2 3` | benchmarks de presets; escribe en `resultados/` |
| `python scripts/auto_tune.py --builtin Iris` | CLI de `busqueda.auto_train` (soporta `--prioridad` y `--method`) |
| `python scripts/busqueda_hparams.py --dataset Iris` | búsqueda aleatoria sobre presets |
| `python scripts/benchmark_automl.py --datasets wine,car,dropout,air` | compara `fixed` vs `random` vs `halving` + sensibilidad |
| `python scripts/matriz_balance_tune.py` | matriz histórica class weight × fixed/auto_tune |
| `python scripts/probar_banco_custom.py` | Adult, Car, Student Dropout |
| `python scripts/prepare_datasets.py` | regenera Iris, Wine y MNIST (usa red) |

## Convenciones que ya se siguen

- Docstrings, comentarios, textos de la UI y columnas de reporte en español; identificadores y
  literales de dominio (`"classification"`, `"regression"`, `"tabular"`, `"image"`) en inglés.
- `from __future__ import annotations` en los módulos; contratos públicos en `dataclass`.
- El doble del motor es `tests/fake_engine.py` (`AUTOML_ENGINE=tests.fake_engine`).
- Checkpoints: `torch.save` atómico (`*.pt.tmp` → replace) con claves `model_state`, `model_config`,
  `train_config`, `preprocessor`, `best_epoch`, `best_val_loss`. `uso_red/paquete.py` los abre con
  `weights_only=True`.

## Cómo correrlo

Directorio de trabajo de la app, `pytest` y scripts: `estudiantes/equipo_automl/`.

- **Local (Python 3.11):**
  ```powershell
  # Instalar torch CPU primero y luego requirements-dev.txt
  python -m pytest -q
  $env:INTAKE_LLM_PROVIDER="mock"; python app.py
  ```
- **Docker:** `docker compose up --build` (o `docker build -t automl-harness:ci estudiantes/equipo_automl`).

## No hacer

- No añadir dependencias ni cambiar el índice CPU de torch si la tarea no lo pide.
- No cambiar las firmas públicas de `trainer_engine` ni las claves del checkpoint (hay tests de checkpoints viejos).
- No usar Test para early stopping, selección de hiperparámetros ni ajuste de preprocesadores.
- No hacer que `intake/` llame `data_manager.prepare_*`, ni aplicar mutaciones sin confirmación del usuario.
- No añadir proveedores LLM de pago (solo `ollama` local o `mock`).
- No meter descargas automáticas en `app.py` ni en el `Dockerfile`.
- No commitear `.venv/`, `.agents/`, `__pycache__/`, `.pytest_cache/`, `.gradio/` ni `*.pt`.
- No sobrescribir reportes históricos en `resultados/` salvo que la tarea sea regenerarlos.
- No lanzar dos instancias Gradio a la vez sobre el mismo checkout (comparten `checkpoints/`).
