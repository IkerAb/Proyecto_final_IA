# Referencia Técnica y de API

Documento de contratos públicos verificados sobre los módulos en `estudiantes/equipo_automl/`, estructura de archivos empaquetados, variables de entorno y utilidades CLI.

---

## 1. Módulos del núcleo determinista

### `data_manager` (`data_manager.py`)

- **Dataclasses y clases:** `data_manager.SplitIndices`, `data_manager.TabularPreprocessor`, `data_manager.ImagePreprocessor`, `data_manager.DataBundle`.
- **Constantes:** `data_manager.BUILTIN_DATASETS`, `data_manager.DATASETS_DIR`, `data_manager.SPLIT_RATIOS`, `data_manager.NA_TOKENS`.
- **Funciones principales:**
  - `data_manager.load_builtin` — carga `"Iris"`, `"Wine Quality (tinto)"` o `"MNIST (2000 imágenes)"` sin particionar.
  - `data_manager.prepare_tabular` — limpia filas, parte `80/10/10`, ajusta `TabularPreprocessor` solo con Train y devuelve `DataBundle`.
  - `data_manager.prepare_images` — valida ZIP/carpeta `<clase>/<imagen>` con protección contra *zip slip*, parte y normaliza por canal en Train.
  - `data_manager.prepare_dataset` — atajo para preparar por nombre o ruta.
  - `data_manager.preprocessor_from_state_dict` — reconstruye `TabularPreprocessor` o `ImagePreprocessor` desde JSON.
  - `data_manager.infer_task`, `data_manager.read_csv`, `data_manager.augment_images`, `data_manager.leakage_report`.

### `trainer_engine` (`trainer_engine.py`)

- **Dataclasses:** `trainer_engine.TrainConfig`, `trainer_engine.EpochLog`, `trainer_engine.TrainResult`.
- **Funciones públicas (contrato fijo):**
  - `trainer_engine.build_model` — construye una red `nn.Module` (MLP secuencial en `"tabular"` o CNN convolucional `_ImageCNN` en `"image"`) según `kind`, `input_shape`, `n_outputs`, `hidden_layers`, `dropout` y `batch_norm`.
  - `trainer_engine.train` — entrena con Adam/SGD, Early Stopping sobre `val_loss`, callbacks `on_epoch_end`/`should_stop` y escritura atómica de checkpoint.
  - `trainer_engine.predict` — inferencia por lotes (`softmax` en clasificación, salida estandarizada en regresión).
  - `trainer_engine.load_checkpoint` — recarga modelo y estado desde `.pt`.

### `busqueda` (`busqueda.py`)

- **Dataclasses:** `busqueda.Trial`, `busqueda.SearchResult`.
- **Funciones principales:**
  - `busqueda.auto_train` — flujo unificado con recomendación estratégica (`recommend_search_strategy`) + `successive_halving` o `random_search`.
  - `busqueda.recommend_search_strategy` — adapta métrica (`val_loss`, `val_recall_macro`, `val_precision_macro`, `val_f1_macro`) según balance y prioridad de negocio.
  - `busqueda.build_search_space` — genera espacio de hiperparámetros adaptado al tamaño del dataset.
  - `busqueda.analyze_trials` y `busqueda.sensitivity_from_table` — resumen de influencia por hiperparámetro.

### `metrics` (`metrics.py`)

- **Constantes:** `metrics.PERCENT_METRICS` (`{"accuracy", "top3_accuracy"}`).
- **Funciones:**
  - `metrics.format_metric` — formatea `accuracy` y `top3_accuracy` como porcentaje (`"96.2%"`), y métricas de error como decimales de 4 dígitos.
  - `metrics.classification_metrics` — calcula `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `auc_macro`, `top3_accuracy` (si `>= 5` clases), `confusion_matrix` y tabla `per_class`.
  - `metrics.regression_metrics` — calcula `mae`, `rmse`, `r2`, `error_mediano` y `sesgo`.
  - `metrics.evaluate_test` y `metrics.summary_rows`.

### `presets` y `ui_theme`

- `presets.DEFAULT_HPARAMS`, `presets.PRESETS`, `presets.load_engine`, `presets.parse_hidden_layers`.
- `ui_theme.render_launchpad_hero`, `ui_theme.render_llm_status`, `ui_theme.render_stage_header`, `ui_theme.step_bar_updates`, `ui_theme.render_alert`, `ui_theme.advertencias_preprocesamiento`, `ui_theme.advertencias_entrenamiento`, `ui_theme.advertencias_autotrain`.

---

## 2. Módulos de datos externos, IA local y empaquetado

### `intake` (`intake/`)

- `intake.run_intake` (`intake/gate.py`) — punto de entrada para todo archivo subido; devuelve `intake.IntakeResult`.
- `intake.IntakeResult`, `intake.ProposedEdit`, `intake.Question` (`intake/schema.py`).
- `intake.llm_client.ollama_host`, `intake.llm_client.ollama_model`, `intake.llm_client.ollama_estado`, `intake.llm_client.ollama_healthy`, `intake.llm_client.resolve_provider`.
- `intake.convert.convert_to_accepted`, `intake.lectura.receta_heuristica`, `intake.context_loader.get_context`.

### `enriquecimiento` (`enriquecimiento/`)

- **Buscador público multi-fuente (`enriquecimiento/catalogos.py`):**
  - `enriquecimiento.buscar_datasets_web` — consulta en paralelo `owid`, `worldbank`, `uci`, `openml`, `huggingface` y `wikipedia` (o URL directa).
  - `enriquecimiento.descargar_dataset_web` — descarga bajo demanda y agrega covariables WDI en datasets con `Code` + `Year`.
  - `enriquecimiento.agregar_covariables_pais` — descarga en paralelo las 4 covariables WDI de Banco Mundial (`NY.GDP.PCAP.CD`, `SP.POP.TOTL`, `SP.URB.TOTL.IN.ZS`, `SP.DYN.LE00.IN`) con fusión determinista por `(Code, Year)`.
  - `enriquecimiento.consulta_pide_pais`, `enriquecimiento.expandir_consulta_en`, `enriquecimiento.parse_arff`, `enriquecimiento.catalogos.puntuar_item_ml`.
- **Cruce web verificado y seguridad (`enriquecimiento/fuentes.py`, `diagnostico.py`, `extractor.py`, `pipeline.py`):**
  - `enriquecimiento.fuentes.validar_url_publica` — bloquea esquemas no HTTP(S), localhost e IPs privadas/reservadas (anti-SSRF).
  - `enriquecimiento.fuentes.detectar_bloqueo_antibot` — detecta HTTP `401/403/429` y retos CAPTCHA lanzando `enriquecimiento.FuenteBloqueadaError`.
  - `enriquecimiento.fuentes.CacheDisco` — caché JSON con TTL en disco, contadores `hits`/`misses` protegidos con `threading.Lock` y escritura atómica.
  - `enriquecimiento.diagnosticar_enriquecimiento`, `enriquecimiento.ejecutar_enriquecimiento`, `enriquecimiento.guardar_resultado`.

### `asistente` (`asistente/`)

- `asistente.perfil.perfil_dataset`, `asistente.perfil.detectar_hallazgos`, `asistente.perfil.Hallazgo`.
- `asistente.acciones.Accion`, `asistente.acciones.Receta`, `asistente.acciones.aplicar_receta`, `asistente.acciones.validar`.
- `asistente.decision.revisar` (y reexportaciones `asistente.decision.ollama_estado`, `asistente.decision.ollama_healthy`).
- `asistente.chat.responder`, `asistente.chat.contexto_sesion`, `asistente.chat.validar_propuesta`.
- `asistente.entrenamiento.aconsejar_entrenamiento`, `asistente.entrenamiento.reglas_entrenamiento`.
- `asistente.significados.desde_documentacion`, `asistente.significados.actuales`, `asistente.significados.guardar`.
- `asistente.preguntas_red.responder`, `asistente.preguntas_red.ejemplos_preguntas`, `asistente.preguntas_red.saludo`.
- `asistente.preguntas_ui.enviar`, `asistente.preguntas_ui.construir`.

### `uso_red` (`uso_red/`)

- `uso_red.paquete.construir_ficha`, `uso_red.paquete.exportar`, `uso_red.paquete.abrir`, `uso_red.paquete.leer_checkpoint`, `uso_red.paquete.columnas_transformadas`, `uso_red.paquete.reemplazar_ficha`.
- `uso_red.biblioteca.guardar_modelo`, `uso_red.biblioteca.listar_modelos`, `uso_red.biblioteca.tabla_modelos`, `uso_red.biblioteca.cargar_modelo`, `uso_red.biblioteca.eliminar_modelo`.
- `uso_red.predictor.Predictor` (`desde_sesion`, `desde_paquete`, `predecir`, `predecir_imagen`, `que_pasaria_si`, `barrido`, `comparar_grupos`, `tabla_lote`), `uso_red.predictor.Prediccion`, `uso_red.predictor.Comparacion`, `uso_red.predictor.Aviso`.
- `uso_red.ui.construir`, `uso_red.ui.usar_sesion`, `uso_red.ui.exportar_sesion`, `uso_red.ui.predecir_archivo`.

---

## 3. Esquema de artefactos empaquetados

### Checkpoint PyTorch (`modelo.pt`)

| Clave | Tipo / contenido | Notas |
|---|---|---|
| `model_state` | `OrderedDict[str, Tensor]` | Pesos de la mejor época en validación |
| `model_config` | `dict` | `kind`, `input_shape`, `n_outputs`, `hidden_layers`, `dropout`, `batch_norm` |
| `train_config` | `dict` | Hiperparámetros serializados de `TrainConfig` |
| `preprocessor` | `dict` | Salida de `state_dict()` del preprocesador |
| `best_epoch` | `int` | Época con menor `val_loss` |
| `best_val_loss` | `float` | Menor pérdida observada en validación |

### Ficha dentro del `.zip` (`ficha.json`, versión `1`)

- `version` (`1`), `creado` (ISO-8601), `nombre`, `tipo`, `tarea`, `objetivo`, `clases`, `imagen`.
- `entradas`: lista de entradas esperadas (`nombre`, `tipo`, `min`/`max`/`mediana` o `categorias`/`ordenada`, `relleno` y opcional `descripcion`).
- `descartadas`: mapa columna → motivo de descarte en Train.
- `metricas_test`: `principal` (`[nombre, valor]`), métricas agregadas, `n_test` y `por_clase`.
- `error_tipico`: percentiles `p50`, `p80`, `p90` de error absoluto en regresión.
- `entrenamiento`: `filas_train`, `particiones`, `mejor_epoca`, `mejor_val_loss`, `hiperparametros`.
- `resumen_train`: estadística observada real en Train (`global` y por columna).
- `efecto_modelo`: sensibilidad marginal (PDP vectorizada por columna sobre hasta 500 filas base).

---

## 4. Variables de entorno

| Variable | Valor por defecto | Dónde se lee | Efecto |
|---|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` (nativo) / `http://host.docker.internal:11434` (Docker) | `intake/llm_client.py` | URL del servidor de Ollama corriendo en la máquina anfitriona |
| `INTAKE_LLM_MODEL` | `context.json` (`qwen2.5:7b`) | `intake/llm_client.py` | Modelo consultado en el servidor de Ollama |
| `INTAKE_LLM_PROVIDER` | `ollama` (`mock` bajo `PYTEST_CURRENT_TEST`) | `intake/llm_client.py` | Activa `"ollama"` o `"mock"` |
| `AUTOML_ENGINE` | `trainer_engine` | `presets.py` | Permite inyectar `tests.fake_engine` |
| `GRADIO_SERVER_NAME` | `127.0.0.1` (`0.0.0.0` en `Dockerfile`) | `app.py` | Interfaz de red de Gradio |
| `GRADIO_SERVER_PORT` | `7860` | `app.py` | Puerto HTTP de Gradio |

---

## 5. Scripts CLI principales

Ejecutar desde `estudiantes/equipo_automl/`:

| Script | Uso principal |
|---|---|
| `scripts/smoke_pipeline_hoy.py` | Smoke completo sin UI (`intake` → `prepare` → `train` → `evaluate` → `infer` → `busqueda`) |
| `scripts/probar_motor.py` | Entrenamiento CLI sobre datasets incluidos (`--dataset`, `--epochs`) |
| `scripts/probar_csv.py` | Entrenamiento CLI sobre cualquier CSV (`--target`, `--task`) |
| `scripts/auto_tune.py` | CLI de `busqueda.auto_train` (`--builtin`, `--method`, `--prioridad`) |
| `scripts/benchmark.py` | Benchmarks de presets con múltiples semillas en `resultados/` |
| `scripts/benchmark_automl.py` | Compara `fixed` vs `random` vs `halving` + tabla de sensibilidad |
| `scripts/enriquecer_csv.py` | Pipeline CLI de diagnóstico y enriquecimiento web por llave |
| `scripts/evaluar_preguntas.py` | Evalúa preguntas en español sobre modelos contra `scripts/banco_preguntas.json` |
| `scripts/verificar_docs.py` | Audita enlaces Markdown, símbolos en AST, cobertura de docstrings y sintaxis Mermaid |
