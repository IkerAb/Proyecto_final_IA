# Arquitectura del Sistema

AutoML Harness separa de forma estricta la **lógica matemática determinista** (preprocesamiento, entrenamiento PyTorch, Auto-Train, métricas e inferencia) de la **capa opcional asistida por LLM** (`Qwen` local vía Ollama). Si Ollama no está disponible o se ejecuta en modo `mock`, la aplicación conserva el 100 % de su flujo funcional mediante reglas deterministas.

---

## 1. Vista general de módulos

```mermaid
flowchart TB
    UI["app.py + ui_theme.py (UI Gradio 5.50)"]
    INTAKE["intake/ (Validación de subida y Polars)"]
    ENRIQ["enriquecimiento/ (Catálogos web, WDI y caché)"]
    ASIST["asistente/ (Perfil, chat lateral y preguntas al modelo)"]
    DM["data_manager.py (Partición 80/10/10 sin data leakage)"]
    BUSQ["busqueda.py (Auto-Train y sensibilidad)"]
    ENG["trainer_engine.py (MLP / CNN PyTorch y checkpoints)"]
    MET["metrics.py (Métricas NumPy y formato porcentaje)"]
    USO["uso_red/ (Paquete ZIP, biblioteca y Predictor)"]
    LLM["Servidor Ollama en el host (qwen2.5:7b)"]

    UI --> INTAKE
    UI --> ENRIQ
    UI --> ASIST
    UI --> DM
    UI --> BUSQ
    UI --> ENG
    UI --> MET
    UI --> USO
    INTAKE -.-> LLM
    ENRIQ -.-> LLM
    ASIST -.-> LLM
    BUSQ --> ENG
    BUSQ --> MET
    USO --> MET
    USO --> DM
    USO --> ENG
```

---

## 2. Flujo sin data leakage y ciclo de vida del modelo

El diseño impone una barrera rígida antes de cualquier cómputo estadístico o ajuste de pesos:

```mermaid
sequenceDiagram
    actor U as Usuario
    participant UI as "app.py (Pasos 1-4)"
    participant IN as "intake / enriquecimiento"
    participant DM as "data_manager"
    participant TR as "busqueda / trainer_engine"
    participant EV as "metrics.evaluate_test"
    participant BIB as "uso_red.biblioteca"

    U->>UI: "Sube archivo, elige builtin o busca en web"
    UI->>IN: "Valida formato, extrae tablas o covariables"
    IN-->>UI: "Archivo CSV o ZIP normalizado"
    U->>UI: "Prepara datos (80 / 10 / 10)"
    UI->>DM: "prepare_tabular() / prepare_images()"
    DM->>DM: "Partición 80/10/10 antes de calcular estadísticos"
    DM->>DM: "fit() SOLO sobre Train (imputación, escalado, percentiles)"
    DM-->>UI: "DataBundle + Leakage Report"
    U->>UI: "Entrena Manual o Automático (Auto-Train)"
    TR->>TR: "Optimiza y aplica Early Stopping SOLO con Train y Val"
    TR-->>UI: "TrainResult (mejor checkpoint en Val)"
    UI->>EV: "Evalúa Test aislado UNA sola vez"
    EV-->>UI: "Métricas reales en Test (% en clasificación)"
    UI->>BIB: "construir_ficha() + guardar_modelo() (.zip)"
    BIB-->>U: "Predictor listo y guardado en checkpoints/biblioteca/"
```

### Garantías clave en código

1. **Partición previa:** `data_manager.prepare_tabular` y `prepare_images` eliminan filas sin objetivo y duplicados exactos antes de dividir índices con `split_indices` (estratificado en clasificación y por cuantiles en regresión).
2. **Ajuste aislado en Train:** medianas, modas, diccionarios one-hot/ordinales, límites de recorte (`clip_bounds_`), media/desviación de features, media/desviación del objetivo y normalización de imágenes se calculan únicamente en `Train`.
3. **Evaluación única en Test:** `busqueda.run_search` y `trainer_engine.train` solo leen `Train` y `Validation`. `metrics.evaluate_test` no retroalimenta el entrenamiento y en `uso_red/ui.py` la `ficha.json` construida tras evaluar se reutiliza directamente al guardar en biblioteca para evitar re-evaluaciones redundantes.

---

## 3. Arquitectura de guardrails para el LLM local

Cuando está activo, Qwen actúa dentro de contratos cerrados validados en Python antes de tocar datos o responder al usuario:

```mermaid
flowchart LR
    CTX["Datos reales y estadísticas (perfil, esquema, ficha)"] --> LLM["Qwen local (Ollama /api/chat)"]
    LLM --> JSON["Salida JSON ajustada a esquema cerrado"]
    JSON --> CITA["Anclaje por cita textual (_aterrizar / extractor)"]
    CITA --> NUM["Verificación numérica contra valores observados"]
    NUM --> OK["Propuesta o respuesta validada"]
    LLM -.->|"Timeout, formato inválido o cifra inventada"| FB["Fallback determinista por reglas"]
    NUM -.->|"Contradicción detectada"| FB
```

| Módulo | Qué decide Qwen | Qué valida o impone el código |
|---|---|---|
| `intake/lectura.py` y `gate.py` | Cómo parsear archivos de texto raros y nombres de columna | `Receta.from_dict` valida delimitadores/saltos; nunca genera ni altera filas; ediciones destructivas exigen confirmación |
| `asistente/decision.py` | Qué opción permitida aplicar por hallazgo (`imputar`, `excluir`, `preguntar`, etc.) | Enum estricto, verificación de números contra el perfil y confirmación obligatoria en posibles fugas de datos |
| `asistente/chat.py` | Respuesta contextual y sugerencia de cambio | Exige cita real de columna existente y tarjeta explícita `Aplicar / Descartar` |
| `asistente/preguntas_red.py` | Intención (`predecir`, `comparar`, `simular`), columna y valores citados | Cita literal obligatoria en el mensaje (`_aterrizar`), coincidencia difusa / sinónimos ES-EN y cálculos reales de `Predictor` + `resumen_train` + `efecto_modelo` |
| `enriquecimiento/` | Diagnóstico de relevancia e interpretación de tablas/páginas | Bloqueo anti-SSRF, detección de retos CAPTCHA/403 sin eludirlos, caché thread-safe y mínimo 40 % de cobertura verificada |

---

## 4. Decisiones técnicas clave

- **Separación de observación histórica (`resumen_train`) y comportamiento aprendido (`efecto_modelo`):** en `uso_red/paquete.py`, la ficha separa los promedios/distribuciones reales observados en Train de la dependencia parcial (PDP) obtenida al variar una columna sobre hasta 500 filas base. Esto evita respuestas causales falsas cuando se pregunta comparando grupos en lenguaje natural.
- **Carga segura de checkpoints (`weights_only=True`):** `uso_red/paquete.leer_checkpoint` deserializa archivos `.pt` externos permitiendo únicamente tensores y tipos escalares básicos de NumPy, evitando ejecución arbitraria de `pickle`.
- **Concurrencia controlada en web:** `enriquecimiento/catalogos.py` consulta catálogos activos (`OWID`, `Banco Mundial`, `UCI`, `OpenML`, `Hugging Face`, `Wikipedia`) y covariables WDI con `ThreadPoolExecutor` manteniendo orden determinista de fusión, respaldado por escritura atómica con bloqueo en `enriquecimiento.fuentes.CacheDisco`.
- **Contenedor ligero acoplado al servidor Ollama del host:** `docker-compose.yml` construye únicamente la aplicación (`automl`) sin incluir binarios ni pesos de LLM dentro de Docker. Cuando el usuario corre un servidor de Ollama en su máquina (`ollama serve`), el contenedor se comunica con él mediante `http://host.docker.internal:11434` (aprovechando aceleración nativa como Apple Metal en Mac sin sobrecarga de virtualización), y si no existe servidor activo cae de inmediato a las reglas deterministas.
