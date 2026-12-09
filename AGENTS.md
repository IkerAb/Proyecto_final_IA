# AGENTS.md

Guía para agentes y colaboradores sobre el árbol integrado del proyecto en `estudiantes/equipo_automl/`.

## Qué es

AutoML Harness: aplicación web Gradio para cargar o buscar datasets tabulares o de imágenes (`<clase>/<imagen>`), revisarlos con intake y asistente local, preprocesarlos con partición 80/10/10 sin data leakage, entrenar un MLP o CNN en PyTorch (manual o con Auto-Train), evaluar una sola vez sobre Test aislado y empaquetar modelos (`.zip`) en una biblioteca persistente para inferencia, simulación *"¿qué pasaría si?"* y preguntas en lenguaje natural. El código del producto vive en [`estudiantes/equipo_automl/`](estudiantes/equipo_automl/).

Flujo principal en `app.py` y `scripts/smoke_pipeline_hoy.py`:

```
carga/upload/web → intake/ → (asistente/ perfil + receta) → data_manager.prepare_*
                 → trainer_engine.train (o busqueda.auto_train)
                 → metrics.evaluate_test → uso_red/ (paquete .zip, biblioteca, Predictor, preguntas_red)
```

Test **nunca** participa en el entrenamiento, en el Early Stopping ni en la búsqueda de hiperparámetros de Auto-Train.

## Stack y dependencias fijadas

Python **3.11** (CI exige `3.11`; la imagen Docker usa `python:3.11.11-slim`).

Dependencias de runtime en [`estudiantes/equipo_automl/requirements.txt`](estudiantes/equipo_automl/requirements.txt):

| Paquete | Versión |
|---|---|
| `torch` | `2.5.1` (índice CPU `https://download.pytorch.org/whl/cpu`) |
| `numpy` | `2.2.6` |
| `pandas` | `2.2.3` |
| `polars` | `2.2.0` |
| `pillow` | `11.3.0` |
| `gradio` | `5.50.0` |
| `pydantic` | `2.10.6` |
| `openpyxl` | `3.1.5` |

Entorno dev en [`estudiantes/equipo_automl/requirements-dev.txt`](estudiantes/equipo_automl/requirements-dev.txt): runtime + `pytest==8.3.4`.

## Estructura del proyecto

```
AGENTS.md, README.md
.github/workflows/pruebas.yml             # pytest + docker build

estudiantes/equipo_automl/
  app.py                  # UI Gradio: Inicio + flujo 4 etapas + Benchmarks + chat lateral
  ui_theme.py             # Tema oscuro, hero, tooltips, barra de etapas y advertencias en vivo
  data_manager.py         # Parseo, partición 80/10/10, preprocesamiento sin leakage, DataBundle
  trainer_engine.py       # MLP/CNN, train, predict, load_checkpoint
  metrics.py              # Métricas NumPy puro y formateo (% para accuracy/top3_accuracy en UI)
  presets.py              # Hiperparámetros por dataset y load_engine()
  busqueda.py             # Auto-Train (Successive Halving, random search, sensibilidad)
  intake/                 # Revisión de upload, lectura Polars/texto y cliente Ollama/mock
  enriquecimiento/        # Búsqueda multi-catálogo (OWID, Banco Mundial, UCI, OpenML, HF, Wiki) y cruce web
  asistente/              # Perfil, recetas, chat lateral, consejo de entrenamiento, significados y preguntas_red
  uso_red/                # Paquete .zip (modelo + ficha/PDP), biblioteca persistente, Predictor y UI paso 4
  docs/                   # Documentación Diátaxis: arquitectura.md, guia_usuario.md, referencia_api.md
  datasets/               # Iris, Wine Quality, MNIST subset y CSVs de benchmarks
  scripts/                # Pruebas CLI, benchmarks, smoke tests, evaluar_preguntas.py y verificar_docs.py
  tests/                  # Suite pytest (incluye tests/fake_engine.py y test_documentacion.py)
  checkpoints/            # Checkpoints .pt y biblioteca/; ignorados por git
  resultados/             # JSON/MD de benchmarks reproducibles
  Dockerfile, docker-compose.yml, pytest.ini
```

`pytest.ini` está en [`estudiantes/equipo_automl/pytest.ini`](estudiantes/equipo_automl/pytest.ini) (`testpaths = tests`, `pythonpath = .`). No hay paquete instalable; los módulos se importan desde `estudiantes/equipo_automl/`.

### UI (`app.py` + `ui_theme.py`)

Vistas principales:

1. `Inicio`: portada (Launchpad) con estado del LLM local (`render_llm_status`), conteo de biblioteca/corridas y accesos directos.
2. `1 · Datos`: datasets incluidos, subida con `intake/`, buscador web multi-fuente (`Oxford · OWID`, `Banco Mundial`, `UCI`, `OpenML`, `Hugging Face`, `Wikipedia`, URL pública) con etiquetas de granularidad (`[País/año]` vs `[Por registro]`), asistente de limpieza, enriquecimiento por llave y preparación `80/10/10`.
3. `2 · Entrenar`: modos unificados **Automático (Auto-Train)** con prioridad de negocio y **Manual** con curvas Train vs Validación en vivo y análisis de sensibilidad.
4. `3 · Test`: métricas reales sobre Test aislado (`accuracy` y `top3_accuracy` mostradas en `%` en UI/tablas, valores flotantes crudos en exportaciones JSON), matriz de confusión / dispersión y exportación `.pt`/`.json`/`.csv`.
5. `4 · Usar red`: carga automática tras entrenar, **Biblioteca** persistente (`.zip`), formulario individual, simulador *¿Qué pasa si cambio un dato?* (barrido y comparación), inferencia por lote CSV, editor de **significados** de columnas (`asistente/significados.py`) y chat **Pregúntale a tu modelo** (`asistente/preguntas_red.py`).
6. `Benchmarks`: historial persistente de corridas de sesión y tablas en `resultados/`.

Más barra lateral `Asistente` (`asistente/chat.py`) con propuestas confirmables (`elegir_objetivo`, `elegir_tarea`, `excluir_columnas`, `fijar_prioridad`).

### Servidor de Ollama local (dependencia opcional en el host) y Docker

- Config base nativa en [`estudiantes/equipo_automl/intake/context.json`](estudiantes/equipo_automl/intake/context.json): proveedor `ollama`, modelo `qwen2.5:7b` y servidor local `http://127.0.0.1:11434`.
- [`estudiantes/equipo_automl/docker-compose.yml`](estudiantes/equipo_automl/docker-compose.yml) empaqueta únicamente el servicio ligero `automl` (sin contenedor LLM interno) y se conecta al **servidor de Ollama corriendo en la máquina anfitriona** mediante `OLLAMA_HOST=http://host.docker.internal:11434` (o usa modo reglas instantáneo si el servidor Ollama del host no está levantado / `INTAKE_LLM_PROVIDER=mock`).
- En `pytest`, si `INTAKE_LLM_PROVIDER` no está definida, `resolve_provider()` usa `mock`. Todas las llamadas a Qwen están acotadas con esquemas JSON cerrados, citas literales (`_aterrizar`), verificación numérica y fallback determinista por reglas.

### Documentación

- [Guía de usuario](estudiantes/equipo_automl/docs/guia_usuario.md)
- [Arquitectura del sistema](estudiantes/equipo_automl/docs/arquitectura.md)
- [Referencia técnica y API](estudiantes/equipo_automl/docs/referencia_api.md)

## Comandos principales

Ejecutar desde `estudiantes/equipo_automl/`:

```powershell
python -m pytest -q
python scripts/verificar_docs.py
python scripts/smoke_pipeline_hoy.py
$env:INTAKE_LLM_PROVIDER="mock"; python app.py
docker compose up --build
```

## Reglas para no romper contratos

- No añadir dependencias ni cambiar el índice CPU de `torch` sin solicitarlo explícitamente.
- No alterar firmas públicas de `trainer_engine` ni claves de checkpoints (`model_state`, `model_config`, `train_config`, `preprocessor`, `best_epoch`, `best_val_loss`).
- No usar Test en Early Stopping, búsqueda de hiperparámetros ni ajuste de preprocesadores.
- No hacer que `intake/` llame `data_manager.prepare_*` ni mute archivos sin confirmación.
- No cambiar las costuras usadas por las pruebas (`decision._llamar_ollama`, `decision.ollama_healthy`, `decision.ollama_estado`, `llm_client.ollama_healthy`, tuplas de retorno de `preguntas_ui.enviar` y `app.buscar_web_ui`).
- No commitear `.venv/`, `.agents/`, `__pycache__/`, `.pytest_cache/`, `.gradio/` ni `*.pt`.
