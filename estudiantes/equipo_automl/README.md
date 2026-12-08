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
| Core Engine & Backprop | `trainer_engine.py` | Integrante 2 | ✅ listo: MLP, CNN, early stopping y checkpoint |
| UI, métricas, Docker y benchmarks | `app.py`, `metrics.py`, `presets.py`, `scripts/benchmark.py`, `Dockerfile` | Integrante 3 | ✅ listo + pruebas |
| Auto-Train y búsqueda de hiperparámetros | `busqueda.py`, `scripts/auto_tune.py`, `scripts/busqueda_hparams.py`, `scripts/benchmark_automl.py` | Integrante 2 / compartido | ✅ listo: Successive Halving, espacio adaptativo y prioridad |
| Intake (revisión LLM local) | `intake/` | compartido (no toca `prepare_*`) | ✅ CSV/ZIP/texto/xlsx; Polars + Qwen/Ollama o mock |
| Enriquecimiento externo opcional | `enriquecimiento/`, `scripts/enriquecer_csv.py` | Integrante 2 / opcional | ✅ Diagnóstico de relevancia, desambiguación de homónimos, anclaje anti-alucinación y caché |
| Asistente de datos y preguntas | `asistente/` (`perfil.py`, `chat.py`, `entrenamiento.py`, `preguntas_red.py`) | compartido | ✅ perfil, recetas, chat lateral, consejo de entrenamiento y preguntas a la red |
| Uso del modelo entrenado | `uso_red/` (`paquete.py`, `predictor.py`, `ui.py`) | compartido | ✅ paquete `.zip`, predicción con avisos y "¿qué pasaría si?" |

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

### Asistente IA local (Qwen + Ollama)

`docker compose up --build` levanta automáticamente tres servicios (`ollama`, `ollama-pull` y
`automl`) para que el asistente conversacional funcione sin APIs externas ni configuración extra:

- **Primera ejecución:** `ollama-pull` descarga `qwen2.5:3b` (~2 GB) una sola vez en el volumen
  persistente `ollama_models`. La interfaz web arranca de inmediato en modo básico por reglas y
  cambia automáticamente a Qwen en cuanto termina la descarga.
- **Requisitos de RAM y tamaño del modelo:** `qwen2.5:3b` corre en CPU en cualquier laptop con
  al menos **8 GB de RAM** (~4 GB libres). Si tienes 16 GB+ y quieres respuestas más ricas:
  ```bash
  INTAKE_LLM_MODEL=qwen2.5:7b docker compose up
  ```
- **Aceleración por GPU NVIDIA (opcional):**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up
  ```
- **Usar un Ollama ya instalado en tu computadora o desactivar el LLM:**
  - Apuntar al Ollama nativo del host: `OLLAMA_HOST=http://host.docker.internal:11434`
  - Forzar modo reglas sin LLM: `INTAKE_LLM_PROVIDER=mock docker compose up automl`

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
python scripts/benchmark_automl.py --datasets wine,car,dropout,air --seeds 42  # fixed vs random vs halving
```

Las pruebas también corren en GitHub Actions (`.github/workflows/pruebas.yml`) en cada push a
`main` y en cada pull request, junto con el build de la imagen Docker.

## Arquitectura

```
upload ─► intake/ (revisa TODO: csv/zip/xlsx/…) ─► data_manager ─► trainer_engine ─► app
          (Ollama qwen2.5:7b o mock)                (Integrante 1)   (Integrante 2)
```

### 0. Intake (`intake/`)

Revisa **todos** los uploads (incluidos CSV/ZIP nativos). Traduce formatos no nativos; propone
ediciones de un catálogo fijo y solo las aplica tras confirmación en la UI. LLM local vía Ollama
(`qwen2.5:7b`); `INTAKE_LLM_PROVIDER=mock` en CI/Docker.

```bash
ollama pull qwen2.5:7b   # opcional
export INTAKE_LLM_PROVIDER=ollama   # o mock
python app.py
```

Las tablas se leen y traducen con **polars** (el resto de la app sigue con pandas: el intake le
entrega un CSV).

**Archivos de texto con una tabla.** Además de CSV, XLSX, TSV, JSON/JSONL y `.gz`, acepta
`.txt`, `.dat`, `.data`, `.prn`, `.asc`, `.md`, `.tab`, `.out` (y cualquier texto con otra
extensión), un CSV con líneas de título o separador raro, y un ZIP que trae los datos y su
documentación (el `.names` de UCI o un `README`). Qwen elige **cómo leerlo** entre opciones
cerradas: formato (separado por un carácter, por espacios, de ancho fijo o Markdown), separador,
si la primera fila es encabezado y cuántas líneas saltar. Si no hay encabezado, propone nombres
de columna sacados de la documentación (aunque esté en prosa). Qwen nunca escribe filas: el
código lee, valida y, si la lectura no es la de un CSV normal, la muestra para que el usuario la
confirme (edición `read_text_table`). Sin Ollama, las mismas decisiones las toman reglas.

**Protecciones frente al LLM.** Solo se hacen las preguntas de `ask_only` (un modelo pequeño
inventaba preguntas sin respuesta y la carga se quedaba esperando); las ediciones que cambian
datos siempre piden confirmación; se descartan ediciones que no corresponden a los datos (comas
decimales donde no las hay, renombrar sin cambios, usar una fila de datos como encabezado); y cada
llamada a Ollama tiene tope de tokens (`limits.max_tokens_llm`, `limits.max_tokens_lectura`).

**Formatos que no se leen** (Apple Numbers, aunque se llame `.csv`; `.xls`; `.ods`; Parquet;
PDF) se rechazan explicando cómo exportarlos.

### 0b. Asistente de datos (`asistente/`, fase 1)

El LLM actúa como **experto en modelos** para un usuario que solo conoce su negocio. En la
pestaña 1, tras elegir la variable a predecir, **🧠 Revisar con el asistente**:

1. `perfil.py` calcula (con código) un perfil del archivo y los **hallazgos**: identificadores,
   columnas constantes o muy vacías, códigos tipo «0 = no se registró», escalas con orden
   (bajo < medio < alto), valores extremos y **posibles fugas** (una columna que por sí sola
   acierta el objetivo). Cada hallazgo es *técnico* (decide el asistente) o *de negocio* (solo el
   usuario sabe la respuesta).
2. `decision.py` le pasa perfil + hallazgos a Qwen, que elige para cada uno una opción **de las
   permitidas** y la explica en lenguaje llano. El código rechaza opciones inventadas y descarta
   explicaciones con números que no salen del perfil; lo que falte lo completan las reglas, así que
   funciona igual sin Ollama. Las fugas se preguntan siempre.
3. El usuario confirma los ajustes técnicos y responde las preguntas de negocio («¿conoces este
   dato antes del resultado?»). Lo que el asistente decidió no preguntar se muestra como opcional.
4. `acciones.py` convierte lo aceptado en una **receta** (`excluir_columnas`, `orden_categorias`,
   `recortar_atipicos`, `marcar_como_nulo`) que se traduce a opciones de `prepare_tabular`. El
   asistente elige *estrategias*, nunca valores: medianas y percentiles se siguen ajustando solo con
   Train. La receta queda en el reporte (`receta_asistente`).

Usa la misma configuración que el intake (`intake/context.json`, `INTAKE_LLM_PROVIDER`).

### 0c. Enriquecimiento externo opcional (`enriquecimiento/`)

Capa opcional (apagada hasta que el usuario pulsa **🔍 Diagnosticar relevancia** o ejecuta `scripts/enriquecer_csv.py`; 0 dependencias extra, patrón ligero `Fetch → Parse HTML → Extracción estructurada`):

- **Diagnóstico local previo a la red (`diagnostico.py`)**: distingue si al dataset le faltan variables predictivas útiles para entrenar (`mejorar_train`) o si falta un atributo puntual para contestar una pregunta específica (`responder_pregunta`), y evita buscar ruido cuando los datos ya bastan (`suficiente`) o cuando la candidata filtraría al `target`.
- **Verificación estricta de relevancia y antialucinación (`fuentes.py`, `extractor.py`)**: valida URLs (anti-SSRF), rechaza retos CAPTCHA/403 sin eludirlos, desambigua homónimos por dominio (`tipo_entidad`), exige cita textual real en el documento para cada valor extraído (si no, `NaN`), descarta columnas constantes o de baja cobertura (`< 40 %`), advierte posible fuga temporal y cachea en disco.

**Chat (fase 2, `chat.py`).** Panel lateral visible en todas las pestañas. El código arma el
*contexto de la sesión* (dataset, objetivo, revisión, receta, partición, entrenamiento, métricas,
pestaña actual y el **siguiente paso**) y Qwen responde solo con eso. Cada mensaje hace dos
llamadas: una para responder y otra corta, con opciones cerradas, para detectar si sale un cambio
(`elegir_objetivo`, `elegir_tarea`, `excluir_columnas`, `fijar_prioridad`). Una segunda pasada
exige los datos de ese cambio con las columnas reales como `enum`. El código además exige que la
columna se haya nombrado en la conversación. El cambio aparece como tarjeta **Aplicar / Descartar** y
al aplicarse se refleja en los controles de la pestaña 1. Qué error pesa más (`fijar_prioridad`) lo
sugiere Qwen y aparece preseleccionado en la tarjeta, pero lo confirma el usuario: con `qwen2.5:7b`
la dirección se acierta 7 de 8 veces (con el modelo anterior, `qwen2.5:1.5b`, 4 de 8).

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

### 2b. AutoML: Auto-Train y búsqueda de hiperparámetros (`busqueda.py`)

- **Auto-Train unificado (`auto_train`, modo por defecto en la pestaña *AutoML · búsqueda*)**:
  - `recommend_search_strategy` elige criterio y pesos mirando solo Train y la prioridad del chat (`val_recall_macro` + `class_weights` para `no_perder_casos`; `val_precision_macro` para `no_falsas_alarmas`; `val_f1_macro` con desbalance o al comparar `class_weights`; `val_loss` en regresión o clasificación balanceada).
  - `build_search_space` adapta `hidden_layers` y fija `batch_size` según el tamaño y tipo de dataset (`16/32/64/128`), explorando `learning_rate`, `hidden_layers`, `dropout`, `weight_decay`, `batch_norm`, `lr_scheduler`, `grad_clip` y (si aplica) `class_weights`.
  - `successive_halving` corre tamizado multi-ronda con el baseline garantizado como candidato #1, descarta rápido los peores en Validation, reentrena al ganador con más épocas y entrega automáticamente el modelo listo a `uso_red/`.
- **Búsqueda aleatoria clásica (`random_search`)** y **análisis de sensibilidad (`analyze_trials`)** también disponibles; `scripts/benchmark_automl.py` compara `fixed` vs `random` vs `halving` midiendo calidad en Test, épocas totales y segundos de CPU. **Test nunca participa en la elección**: se evalúa una sola vez con el ganador.

### 3. UI, métricas, uso de la red y benchmarks

- **Pestañas**: 1 Datos (vista previa, objetivo, tarea, columnas a excluir, opciones de
  preprocesamiento, asistente de datos, reporte y `avisos`) → 2 Entrenamiento (hiperparámetros,
  mejoras opcionales, curva Train vs Val en vivo) → AutoML (Auto-Train con poda multi-ronda o búsqueda aleatoria; el ganador se carga en la pestaña 2) → 3 Evaluación en Test (métricas, matriz de confusión,
  métricas por clase o predicho vs real, descarga del `.pt`, exportación JSON + CSV) →
  4 Inferencia (ejemplos de Test + **Usar el modelo** de `uso_red/`: sincronización automática al terminar de entrenar, exportar/abrir `.zip`, formulario con rangos de Train, predicción por CSV, *¿Qué pasaría si?* y *Pregúntale a tu modelo* en lenguaje natural) → Benchmarks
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
├── busqueda.py             # Auto-Train (Successive Halving + random search + sensibilidad)
├── intake/                 # revisión de uploads y lectura Polars + Qwen/mock
├── enriquecimiento/        # capa web opcional: diagnóstico, fetch/parse, desambiguación y anclaje
├── asistente/              # perfil de datos, chat lateral y preguntas en lenguaje natural
├── uso_red/                # paquete .zip, Predictor con avisos y "¿qué pasaría si?"
├── datasets/               # Iris, Wine Quality, MNIST subset y CSV de banco custom
├── scripts/                # prepare_datasets.py, benchmark.py, benchmark_automl.py, auto_tune.py, etc.
├── tests/                  # pytest + doble de prueba del motor
├── checkpoints/            # .pt generados (ignorados por git)
├── resultados/             # benchmarks.json / benchmarks.md / benchmark_automl.md
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```
