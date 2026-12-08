# Guía de Usuario — AutoML Harness

Esta guía explica cómo poner en marcha la aplicación, preparar datos tabulares o de imágenes, entrenar modelos manualmente o con Auto-Train y utilizar las redes guardadas.

---

## 1. Inicio rápido

### Opción A: Docker (CPU o GPU NVIDIA)

1. Sitúate en `estudiantes/equipo_automl/`.
2. Inicia la pila completa:
   ```bash
   docker compose up --build
   ```
   Si cuentas con GPU NVIDIA en Linux/WSL2:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
   ```
3. Abre [http://localhost:7860](http://localhost:7860).
4. En el hero de **Inicio**, el indicador muestra si Ollama está descargando `qwen2.5:3b` (primera vez) o si ya quedó listo (`Asistente IA: Qwen local listo`). Mientras descarga, puedes usar toda la aplicación en modo básico por reglas.

> [!TIP]
> Si ya usas Ollama directamente en tu computadora y no quieres duplicar modelos dentro de Docker, ejecuta:
> `OLLAMA_HOST=http://host.docker.internal:11434 docker compose up automl`

### Opción B: Ejecución local en Python 3.11

```bash
cd estudiantes/equipo_automl
python -m venv .venv
# Activa el entorno (.venv\Scripts\Activate.ps1 en Windows o source .venv/bin/activate en Linux/macOS)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python app.py
```

Si ejecutas Ollama localmente (`ollama serve`), descarga el modelo configurado en `intake/context.json` (`ollama pull qwen2.5:7b`) o define `INTAKE_LLM_MODEL=qwen2.5:3b`. Para ejecutar sin LLM local, define `INTAKE_LLM_PROVIDER=mock`.

---

## 2. Paso a paso en la interfaz

### Paso 1 · Datos (`1 · Datos`)

Dispones de tres maneras de cargar información:

1. **Datasets incluidos:** `Iris` (clasificación 3 clases), `Wine Quality (tinto)` (regresión o clasificación) y `MNIST (2000 imágenes)` (clasificación 10 dígitos).
2. **Subir archivo:** acepta `.csv`, `.xlsx` (permite elegir hoja), `.tsv`, `.json`, `.jsonl`, `.gz`, texto tabular (`.txt`, `.dat`, `.data`, `.md`, etc.) y `.zip` / `.tar` con imágenes organizadas por subcarpeta `<clase>/<imagen>`. Al subir un archivo se activa automáticamente **Intake** para revisar formato y sugerir correcciones confirmables.
3. **Buscar dataset en la web:** escribe un tema en español o inglés (p. ej. *"obesidad por país"*) o pega una URL pública directa, y marca uno o varios catálogos:
   - `Oxford · OWID` y `Banco Mundial`: series agregadas por **País / año** (se enriquecen automáticamente con covariables WDI: PIB per cápita, población, población urbana y esperanza de vida).
   - `UCI (UC Irvine)`, `OpenML`, `Hugging Face` y `Wikipedia (ES/EN)`: datasets por registro o tablas web.
   - Antes de importar, la vista previa muestra la insignia de granularidad: `[País/año]` frente a `[Por registro]`.

**Limpieza y preparación (`80 / 10 / 10`):**

- Selecciona la **Variable a predecir** y confirma la **Tarea** (`Clasificación` o `Regresión`) y **Columnas a excluir**.
- Pulsa **Revisar con el asistente** si quieres detectar IDs, centinelas (como `999`), valores atípicos o posibles fugas de datos (*data leakage*).
- Pulsa **Preparar datos (80 / 10 / 10)** para generar `Train`, `Validation` y `Test`.

### Paso 2 · Entrenar (`2 · Entrenar`)

Elige entre dos modos dentro de la misma vista:

- **Automático (Auto-Train):**
  - Elige método (**Auto-Train (halving)** multi-ronda o **Búsqueda aleatoria**), número de intentos y épocas máximas.
  - Si indicaste al asistente lateral qué error te cuesta más (por ejemplo *"no quiero falsos negativos"*), Auto-Train adapta automáticamente la métrica de validación y los pesos por clase (`prioridad`).
  - Al finalizar, reentrena al ganador y lo deja evaluado y guardado en la biblioteca.
- **Manual:**
  - Ajusta `learning rate`, `batch size`, capas ocultas (`64, 32`), `dropout`, `L2`, `paciencia` de Early Stopping y mejoras opcionales (`BatchNorm`, `scheduler plateau`, `grad_clip`, pesos por clase, `augment` en imágenes).
  - La UI muestra advertencias preventivas en vivo ante combinaciones propensas a divergencia o sobreajuste y grafica **Train vs Validación** por época.

### Paso 3 · Test (`3 · Test`)

- Reporta el desempeño real **una sola vez** sobre el 10 % sellado:
  - En clasificación: `accuracy` y `top3_accuracy` en porcentaje (`%`), `F1 macro`, precisión/recall por clase y matriz de confusión.
  - En regresión: `RMSE`, `MAE`, `R²`, error mediano, sesgo y gráfica real vs predicho.
- Permite explorar ejemplos individuales de Test y descargar los resultados completos (`.json` con métricas numéricas sin redondeo, `.csv` de corridas y `.pt` del checkpoint).

### Paso 4 · Usar red y Biblioteca (`4 · Usar red`)

Cada entrenamiento exitoso queda guardado automáticamente en `checkpoints/biblioteca/` como un archivo `.zip` reutilizable entre reinicios.

Dentro de esta pestaña puedes:

1. **Gestionar modelos guardados:** cargar cualquier red anterior de la biblioteca, refrescar, eliminar o subir un `.zip`/`.pt` externo.
2. **Predecir un caso y simular (*¿Qué pasa si?*):** rellena el formulario con valores reales (previamente poblado con valores típicos de Train), compara un escenario cambiando una sola columna o genera curvas de barrido completas para una variable.
3. **Predecir muchas filas (CSV):** sube un CSV y descarga una copia con la columna predicha, probabilidades/rango y columna de avisos si hubo valores fuera de rango.
4. **Significados de columnas:** documenta brevemente qué significa cada columna (manualmente o extrayéndolo desde documentación pegada con Qwen) para mejorar la interpretación del chat.
5. **Pregúntale a tu modelo:** caja conversacional diseñada específicamente para el modelo activo con 3 capacidades:
   - **Predecir un caso:** *"Edad 32, fuma sí, IMC 29..."* (recuerda datos entre turnos).
   - **Comparar grupos / variables:** *"¿Cuál género tiene más obesidad?"* o *"¿Cómo cambia según si es fumador?"* (combina estadísticas reales de Train con la sensibilidad aprendida por la red).
   - **Variar un dato (simulación):** *"¿Qué pasa si subo la edad a 55?"*

---

## 3. Solución de problemas frecuentes

| Síntoma | Causa habitual | Qué hacer |
|---|---|---|
| El hero muestra `Asistente IA: modo básico sin LLM (reglas)` | Ollama sigue descargando `qwen2.5:3b` o no está iniciado | En Docker, espera 1–3 min a que `ollama-pull` termine o revisa `docker compose logs ollama-pull`. En local, ejecuta `ollama serve` y `ollama pull qwen2.5:7b` |
| Respuestas del chat lentas o timeout en CPU | Modelo grande (`qwen2.5:7b`) en equipo sin GPU o poca RAM | Cambia a un modelo más ligero (`INTAKE_LLM_MODEL=qwen2.5:3b`) o usa GPU con `docker-compose.gpu.yml` |
| Un dataset web tiene `[País/año]` en vez de individuos | La búsqueda encontró estadísticas agregadas por país (p. ej. Banco Mundial / OWID) | Si necesitas pacientes/personas individuales, marca únicamente `UCI`, `OpenML` o `Hugging Face`, o revisa la etiqueta `[Por registro]` antes de importar |
| El buscador web devuelve `Acceso rechazado (403)` o mención a CAPTCHA | El sitio bloqueó peticiones automáticas | El sistema no elude bloqueos ni CAPTCHAs; descarga el CSV manualmente desde tu navegador y súbelo en **Subir archivo** |
| Error `No existe ninguna feature utilizable` al preparar datos | Todas las columnas eran IDs únicos, constantes o superaban el límite de nulos | Revisa la columna de objetivo elegida y revisa las exclusiones o el porcentaje máximo de nulos |
