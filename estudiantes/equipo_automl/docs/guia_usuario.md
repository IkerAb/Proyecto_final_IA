# Guía de Usuario — AutoML Harness

Esta guía explica cómo poner en marcha la aplicación, preparar datos tabulares o de imágenes, entrenar modelos manualmente o con Auto-Train y utilizar las redes guardadas.

---

## 1. Inicio rápido y dependencia del servidor de Ollama

Esta versión mantiene la imagen Docker ligera (**sin empaquetar ningún LLM dentro del contenedor**). El motor completo de AutoML (PyTorch, Auto-Train, métricas, biblioteca y simulador) funciona por sí solo; las funciones conversacionales con IA dependen opcionalmente de tener un **servidor de Ollama corriendo en tu computadora** (por ejemplo, aprovechando de forma nativa Apple Silicon M1/M2/M3/M4 o CPU/GPU local sin virtualización extra).

### Paso previo opcional: levantar el servidor de Ollama en tu computadora

1. Instala Ollama desde [ollama.com](https://ollama.com) en tu Mac, Windows o Linux.
2. Descarga el modelo configurado por defecto (`qwen2.5:7b`, o `qwen2.5:3b` en equipos con menos RAM) y asegúrate de que el servidor esté activo:
   ```bash
   ollama serve
   ollama pull qwen2.5:7b
   ```
   > [!NOTE]
   > En **macOS y Windows**, la aplicación de Ollama ya escucha peticiones locales y es accesible desde Docker mediante `host.docker.internal:11434`. En **Linux**, si vas a usar Docker, inicia el servidor con `OLLAMA_HOST=0.0.0.0:11434 ollama serve` para que el contenedor pueda alcanzarlo. Si no levantas ningún servidor de Ollama, la app arranca al instante en **modo básico por reglas** sin errores.

### Opción A: Docker ligero (`automl-harness`)

1. Sitúate en `estudiantes/equipo_automl/`.
2. Construye y levanta el contenedor de la aplicación:
   ```bash
   docker compose up --build
   ```
3. Abre [http://localhost:7860](http://localhost:7860).
4. En el hero de **Inicio**, el indicador confirma si detectó tu servidor de Ollama (`Asistente IA: Qwen local listo (qwen2.5:7b)`) o si está operando en modo básico por reglas (`Asistente IA: modo básico sin LLM (reglas)`).

> [!TIP]
> Si en tu servidor de Ollama descargaste otro tamaño de modelo (p. ej. `qwen2.5:3b`), indícalo al levantar el contenedor:
> `INTAKE_LLM_MODEL=qwen2.5:3b docker compose up`
> Y si deseas forzar el modo instantáneo por reglas aunque Ollama esté abierto:
> `INTAKE_LLM_PROVIDER=mock docker compose up`

### Opción B: Ejecución directa en Python 3.11 (sin Docker)

```bash
cd estudiantes/equipo_automl
python -m venv .venv
# Activa el entorno (.venv\Scripts\Activate.ps1 en Windows o source .venv/bin/activate en Linux/macOS)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python app.py
```

En ejecución nativa, [`intake/context.json`](../intake/context.json) consulta automáticamente al servidor de Ollama en `http://127.0.0.1:11434` con el modelo `qwen2.5:7b` (configurable con `OLLAMA_HOST` e `INTAKE_LLM_MODEL`), o pasa a modo reglas con `INTAKE_LLM_PROVIDER=mock`.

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
| El hero muestra `Asistente IA: modo básico sin LLM (reglas)` | No hay un servidor de Ollama activo en la computadora o el contenedor no lo alcanza | Inicia `ollama serve` en tu equipo y verifica `ollama pull qwen2.5:7b` (en Linux con Docker usa `OLLAMA_HOST=0.0.0.0:11434 ollama serve`) |
| El hero muestra `servidor Ollama activo, falta modelo` | Tu servidor de Ollama responde, pero no tiene descargado el modelo esperado | Ejecuta `ollama pull qwen2.5:7b` en tu computadora o ajusta `INTAKE_LLM_MODEL` al modelo que ya tengas en `ollama list` |
| Respuestas del chat lentas o timeout en CPU sin GPU | `qwen2.5:7b` es pesado para laptops sin GPU dedicada o sin Apple Silicon | Descarga un modelo más ligero en tu servidor Ollama (`ollama pull qwen2.5:3b` o `qwen2.5:1.5b`) y define `INTAKE_LLM_MODEL=qwen2.5:3b` (o usa `INTAKE_LLM_PROVIDER=mock`) |
| Un dataset web tiene `[País/año]` en vez de individuos | La búsqueda encontró estadísticas agregadas por país (p. ej. Banco Mundial / OWID) | Si necesitas pacientes/personas individuales, marca únicamente `UCI`, `OpenML` o `Hugging Face`, o revisa la etiqueta `[Por registro]` antes de importar |
| El buscador web devuelve `Acceso rechazado (403)` o mención a CAPTCHA | El sitio bloqueó peticiones automáticas | El sistema no elude bloqueos ni CAPTCHAs; descarga el CSV manualmente desde tu navegador y súbelo en **Subir archivo** |
| Error `No existe ninguna feature utilizable` al preparar datos | Todas las columnas eran IDs únicos, constantes o superaban el límite de nulos | Revisa la columna de objetivo elegida y revisa las exclusiones o el porcentaje máximo de nulos |
