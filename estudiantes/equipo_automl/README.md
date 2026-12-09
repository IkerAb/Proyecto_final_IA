# AutoML Harness — PyTorch · Anti-Leakage Studio

Plataforma visual en **PyTorch + Gradio + Docker** para preparar datasets tabulares o de imágenes sin fuga de datos (*data leakage*), entrenar redes neuronales (MLP o CNN) de forma manual o mediante **Auto-Train**, evaluar una sola vez sobre un Test Set sellado y reutilizar modelos empaquetados desde una biblioteca persistente, con integración opcional a un **servidor de Ollama local** en la máquina anfitriona.

## Cómo correrlo

Necesitas Docker. Desde esta carpeta:

```bash
docker compose up --build
```

Y luego abre <http://localhost:7860>. Así ya funciona todo el flujo (datos, Auto-Train, Test y
uso de la red) con reglas deterministas.

Para activar el asistente con Qwen, ten corriendo Ollama en tu computadora antes de levantar
el contenedor (el contenedor se conecta solo a `host.docker.internal:11434`):

```bash
ollama pull qwen2.5:7b      # una vez; con poca RAM usa qwen2.5:3b e INTAKE_LLM_MODEL=qwen2.5:3b
ollama serve                # en Linux: OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

No hay que bajar datos ni llaves: los datasets de ejemplo vienen en `datasets/` y las redes que
entrenes se guardan en `checkpoints/biblioteca/` (se ignora en git). Las variables opcionales
están en [`.env.example`](.env.example).

## Datos y modelos

- **Datasets incluidos** (`datasets/`, públicos y pequeños): Iris, Wine Quality (tinto), Adult,
  Car Evaluation, Default of Credit Card Clients, Predict Students' Dropout, Student
  Performance y Air Quality, todos del [UCI Machine Learning Repository](https://archive.ics.uci.edu)
  (CC BY 4.0), y 2,000 imágenes de MNIST (CC BY-SA 3.0).
- **Tus datos:** se suben desde la interfaz (CSV, Excel, JSON, ZIP de UCI, imágenes) o se buscan
  con el buscador web (UCI, OpenML, Banco Mundial, OWID, Hugging Face, Wikipedia).
- **Modelos:** no se sube ninguno. Cada red entrenada se guarda como `.zip` en
  `checkpoints/biblioteca/`. El LLM (`qwen2.5:7b` o `qwen2.5:3b`) lo descarga Ollama.

## Documentación del proyecto

| Documento | Qué cubre | Cuándo leerlo |
|---|---|---|
| [**Guía de usuario**](docs/guia_usuario.md) | Docker ligero + conexión a servidor de Ollama en tu equipo, flujo en 4 pasos, buscador web, biblioteca y preguntas al modelo | Para usar o demostrar la aplicación |
| [**Arquitectura**](docs/arquitectura.md) | Diagramas Mermaid de componentes, flujo anti-leakage 80/10/10, guardrails frente al servidor Ollama y decisiones de diseño | Para entender cómo funciona por dentro |
| [**Referencia técnica / API**](docs/referencia_api.md) | Módulos, firmas públicas verificadas, esquema `ficha.json`, variables de entorno y scripts CLI | Para integrar o extender módulos |

---

## Puesta en marcha rápida

### 1. Con Docker (contenedor ligero conectado al servidor Ollama de tu computadora)

```bash
cd estudiantes/equipo_automl
docker compose up --build        # http://localhost:7860
```

`compose.yaml` construye y levanta únicamente el contenedor ligero `automl` (sin descargar ni ejecutar un contenedor LLM dentro de Docker):

- **Dependencia opcional de servidor de Ollama en tu equipo:** para activar las funciones conversacionales con Qwen (aprovechando directamente el CPU o GPU *Metal*/CUDA nativo de tu Mac o PC), ten corriendo un servidor de Ollama en tu computadora:
  ```bash
  # En tu computadora anfitriona (fuera de Docker):
  ollama serve
  ollama pull qwen2.5:7b          # o un modelo más ligero como qwen2.5:3b
  ```
  El contenedor `automl` se conecta automáticamente a ese servidor vía `OLLAMA_HOST=http://host.docker.internal:11434`. *(En Linux, inicia el servidor del host con `OLLAMA_HOST=0.0.0.0:11434 ollama serve` para aceptar conexiones desde el contenedor).*
- **Cambiar el modelo del servidor Ollama o correr sin servidor LLM:**
  - Elegir otro modelo instalado en tu Ollama: `INTAKE_LLM_MODEL=qwen2.5:3b docker compose up`
  - Ejecutar 100 % por reglas deterministas sin servidor Ollama: `INTAKE_LLM_PROVIDER=mock docker compose up`

### 2. Entorno local en Python (3.11)

```bash
cd estudiantes/equipo_automl
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python app.py                    # http://127.0.0.1:7860
```

La configuración nativa en [`intake/context.json`](intake/context.json) apunta a `qwen2.5:7b` en `http://127.0.0.1:11434`. Si Ollama no está corriendo, la app cambia automáticamente al modo básico por reglas sin fallar.

---

## Flujo guiado en 4 pasos

1. **`Inicio` (Launchpad):** muestra el estado del asistente IA local (`Qwen` vs reglas), número de redes en biblioteca, corridas registradas y accesos al flujo de entrenamiento o biblioteca.
2. **`1 · Datos`:** carga datasets incluidos (`Iris`, `Wine Quality (tinto)`, `MNIST (2000 imágenes)`), archivos propios vía [`intake/`](intake/) (CSV, XLSX multi-hoja, TSV, JSON/JSONL, `.gz`, texto tabular con o sin encabezado, ZIP/TAR/carpeta de imágenes), o tablas públicas con el **buscador web multi-fuente** (`Oxford · OWID`, `Banco Mundial`, `UCI`, `OpenML`, `Hugging Face`, `Wikipedia` o URL pública directa). Distingue conjuntos `[País/año]` (enriquecidos con covariables WDI del Banco Mundial) de `[Por registro]`. Antes de partir `80/10/10`, ofrece revisión y limpieza asistida ([`asistente/`](asistente/)) y cruce web opcional ([`enriquecimiento/`](enriquecimiento/)).
3. **`2 · Entrenar`:** unifica **Automático (Auto-Train)** — Successive Halving multi-ronda adaptado al dataset y prioridades del negocio, o búsqueda aleatoria — y **Manual** con curvas Train vs Validación en vivo y análisis de sensibilidad.
4. **`3 · Test`:** evalúa una única vez al mejor checkpoint sobre el 10 % sellado. Muestra `accuracy` y `top3_accuracy` en porcentaje (`%`), `F1 macro`, matriz de confusión, `RMSE`/`MAE`/`R²`, descarga de `.pt` y exportación JSON/CSV con valores numéricos exactos.
5. **`4 · Usar red` y `Biblioteca`:** guarda automáticamente cada red entrenada como paquete `.zip` (`modelo.pt` + `ficha.json`) en `checkpoints/biblioteca/`. Permite predecir fila a fila, simular cambios (*¿Qué pasa si...?* y barrido PDP), evaluar archivos CSV completos, documentar columnas (`significados`) y consultar el modelo en lenguaje natural con 3 intenciones (predecir un caso, comparar grupos/variables y variar un dato).
6. **`Benchmarks` y `Asistente` lateral:** historial persistente de corridas, resultados reproducibles en [`resultados/`](resultados/) y chat lateral con propuestas confirmables de objetivo, tarea, exclusiones y prioridad de negocio.

---

## Mapa del código

| Ruta | Responsabilidad | Enlace |
|---|---|---|
| `app.py`, `ui_theme.py` | Interfaz Gradio, enrutamiento de vistas, barra de etapas y tema oscuro | [app.py](app.py) |
| `data_manager.py` | Ingesta tabular e imágenes, partición 80/10/10 estratificada y `TabularPreprocessor` / `ImagePreprocessor` | [data_manager.py](data_manager.py) |
| `trainer_engine.py` | `TabularMLP`, `SimpleCNN`, `train()` con Early Stopping, `predict()` y checkpoints | [trainer_engine.py](trainer_engine.py) |
| `busqueda.py` | Auto-Train (Successive Halving), búsqueda aleatoria y sensibilidad de hiperparámetros | [busqueda.py](busqueda.py) |
| `metrics.py`, `presets.py` | Métricas en NumPy puro, formato en `%` y presets compartidos con benchmarks | [metrics.py](metrics.py) |
| `intake/` | Validación de archivos, lectura con Polars/texto y cliente Ollama/mock | [intake/](intake/) |
| `enriquecimiento/` | Buscador multi-catálogo en paralelo, covariables WDI, verificación anti-SSRF y caché en disco | [enriquecimiento/](enriquecimiento/) |
| `asistente/` | Perfilado, decisiones validadas, chat lateral, consejo de entrenamiento, significados y preguntas al modelo | [asistente/](asistente/) |
| `uso_red/` | Empaquetado `.zip` (`ficha.json` + resumen Train + efectos PDP), biblioteca persistente, `Predictor` y UI | [uso_red/](uso_red/) |
| `scripts/` | CLI del motor, benchmarks, pruebas de preguntas y verificador documental | [scripts/](scripts/) |
| `tests/` | Suite offline `pytest` con doble de prueba `fake_engine.py` | [tests/](tests/) |

---

## Verificación y pruebas

```bash
python -m pytest -q                                       # Suite completa (incluye verificación de docs)
python scripts/verificar_docs.py                          # Enlaces Markdown, símbolos AST, docstrings >= 90% y Mermaid
python scripts/smoke_pipeline_hoy.py                      # Smoke end-to-end sin Gradio
python scripts/benchmark.py --seeds 1 2 3                 # Presets en 3 semillas -> resultados/
python scripts/benchmark_automl.py --datasets wine,car,dropout,air --seeds 42
python scripts/evaluar_preguntas.py                       # Batería de preguntas al modelo
```

La imagen de Docker corre la suite completa de `pytest` durante el build: si una prueba falla, la imagen no se construye. En el repositorio de desarrollo del equipo, GitHub Actions repite las pruebas y el build en cada *push* y *pull request*.
