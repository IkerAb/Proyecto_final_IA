# Diagnóstico — Adult / Car / Dropout

Semilla única 42. Regla previa: éxito si accuracy ≥ mayoría + 5 pp y baja train_loss.
Artefacto medido: `resultados/banco_custom.json` vía `scripts/probar_banco_custom.py`.

## Números (test, una vez)

| dataset | mayoría | acc | gap | F1 macro | peor clase (recall) |
|---|---:|---:|---:|---:|---|
| Adult | 0.759 | 0.856 | +9.6 pp | 0.795 | `>50K` 0.65 |
| Car | 0.703 | 0.988 | +28.5 pp | 0.973 | `good` 0.86 (n=7) |
| Dropout | 0.500 | 0.783 | +28.3 pp | 0.703 | `Enrolled` 0.37 |

Limiter: una corrida por dataset. No leer gaps &lt; 1 pp. El techo lo marca el loss sin pesos de clase y el tamaño de Val/Test, no el CPU.

## Fallas mayores (raíz → síntoma)

### 1. Clase intermedia `Enrolled` (Dropout) — falla fuerte de producto

- Síntoma: 50/79 Enrolled mal (32→Graduate, 18→Dropout). F1 0.43.
- Raíz: `CrossEntropyLoss()` sin pesos (`trainer_engine.py`). Enrolled es la clase menor y semánticamente “entre” Dropout y Graduate. El motor optimiza accuracy/val_loss global y cede esa clase.
- No es bug de backprop: train_loss baja (0.91→0.46) y Graduate/Dropout salen bien.

### 2. Falsos negativos `>50K` (Adult) — falla moderada

- Síntoma: 276 ricos predichos como `<=50K`; recall 0.65 vs 0.92 en la mayoría.
- Raíz: desbalance ~3:1 + CE sin peso. El modelo gana +9.6 pp sobre mayoría, pero el error de negocio (si lo hubiera) está en la minoría.

### 3. Fricción de carga antes del motor — falla de pipeline/UI

- `car.csv` con header real: `csv.Sniffer().has_header` a veces dice que no hay header → columnas `col_*` y `prepare_dataset` no encuentra `class`.
- `dropout/data.csv` usa `;` (el sniffer sí lo pilla; `pd.read_csv` crudo no).
- ZIPs anidados (Student Performance previo) entran por ruta de imágenes.

El motor no falla aquí. El usuario de Gradio sí.

### 4. Car no es falla del motor

Control positivo: estructura tabular pequeña y casi determinante → acc 0.988, F1 macro 0.97. Dos confusiones en test. Sirve de cota superior del harness actual.

## Soluciones, viabilidad y dificultad

| # | Solución | Ataque | Dificultad | Viabilidad curso/demo | Notas |
|---|---|---|---|---|---|
| A | `class_weight` / `CrossEntropyLoss(weight=…)` desde frecuencias de Train, flag en `TrainConfig` | 1, 2 | Baja–media | Alta | Cambio local en motor + UI opcional. No rompe firmas si el peso es opcional con default None. |
| B | Umbral en Val para binario Adult (no argmax a 0.5 implícito) | 2 | Baja | Alta solo binario | No ayuda a Enrolled (3 clases). |
| C | Grid `auto_tune` (lr, hidden, dropout) Fase A | marginal en 1–2 | Media | Alta (ya planeada) | No sustituye pesos; puede subir un poco Adult/Dropout. |
| D | Arreglar detección de header (si fila 0 es todo texto y `col_*`) en `read_csv` / `prepare_dataset` | 3 | Baja | Alta | Desbloquea Car por UI sin script. |
| E | Mensaje Gradio: CSV con `;`, ZIP anidado, forzar tarea | 3 | Baja | Alta | Solo copy/UX. |
| F | Oversampling / focal loss | 1, 2 | Media–alta | Media | Más código y riesgos; A suele bastar. |
| G | Redefinir Dropout como binario Graduate vs Dropout (tirar o fusionar Enrolled) | 1 | Baja (datos) | Media | Cambia la pregunta del dataset. |
| H | Más capas / CNN-style | — | — | Baja ROI | Car ya satura; Adult/Dropout no piden profundidad. |

## Orden recomendado

1. **D + E** (carga): barato, evita falsos “el motor no sirve” en demo.
2. **A** (pesos de clase): mayor impacto medible en Enrolled y `>50K`.
3. **C** (auto_tune): historia AutoML encima del contrato.
4. Dejar F/G/H fuera del primer corte salvo que A no mueva Enrolled.

## Qué no diagnosticar como falla del motor

- Accuracy Adult 0.856 “baja” frente a gradient boosting de leaderboards: el harness es MLP genérico sin target encoding fino.
- Un error en Car (`good`→`acc`) con soporte 7: ruido de test, no regresión.
