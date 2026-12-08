# AutoML Harness — PyTorch · Anti-Leakage Studio

Plataforma visual en **PyTorch + Gradio + Docker** para preparar datasets tabulares o de imágenes sin fuga de datos (*data leakage*), entrenar redes neuronales (MLP o CNN) de forma manual o mediante **Auto-Train**, evaluar una sola vez sobre un Test Set sellado y reutilizar modelos empaquetados desde una biblioteca persistente con asistente conversacional local (**Qwen vía Ollama**).

## Documentación del proyecto

| Documento | Qué cubre | Cuándo leerlo |
|---|---|---|
| [**Guía de usuario**](docs/guia_usuario.md) | Docker + Qwen local, flujo completo en 4 pasos, buscador web, biblioteca y preguntas al modelo | Para usar o demostrar la aplicación |
| [**Arquitectura**](docs/arquitectura.md) | Diagramas Mermaid de componentes, flujo anti-leakage 80/10/10, guardrails del LLM y decisiones de diseño | Para entender cómo funciona por dentro |
| [**Referencia técnica / API**](docs/referencia_api.md) | Módulos, firmas públicas verificadas, esquema `ficha.json`, variables de entorno y scripts CLI | Para integrar o extender módulos |

---

## Puesta en marcha rápida

### 1. Con Docker (recomendado, incluye Ollama + Qwen local)

```bash
cd estudiantes/equipo_automl
docker compose up --build        # http://localhost:7860
```

`docker-compose.yml` levanta tres servicios automáticos (`ollama`, `ollama-pull` y `automl`):

- **Descarga única en volumen persistente:** `ollama-pull` descarga `qwen2.5:3b` (~2 GB, corre en CPU desde ~8 GB de RAM) una sola vez en `ollama_models`. La UI arranca al instante en modo básico y activa Qwen automáticamente al concluir la descarga.
- **Modelo más capaz (si tienes 16 GB+ RAM):**
  ```bash
  INTAKE_LLM_MODEL=qwen2.5:7b docker compose up
  ```
- **Aceleración con GPU NVIDIA (opcional):**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up
  ```
- **Usar un Ollama ya instalado en tu equipo o ejecutar sin LLM:**
  - Ollama del host: `OLLAMA_HOST=http://host.docker.internal:11434 docker compose up automl`
  - Solo reglas deterministas (sin descargar modelos): `INTAKE_LLM_PROVIDER=mock docker compose up automl`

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

GitHub Actions (`.github/workflows/pruebas.yml`) ejecuta automáticamente `pytest` completo y construye la imagen Docker en cada *push* y *pull request*.
