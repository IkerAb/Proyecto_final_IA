# Viabilidad: que hidden_layers e hiperparámetros se elijan solos

Fecha de los probes: corrida local con `scripts/probar_casos.py` (9/9 PASS). Ver [probes.md](probes.md).

## Veredicto

**Sí es viable**, como una capa **encima** del motor actual. No hace falta reescribir `build_model` / `train` / `predict` / `load_checkpoint`.

El motor ya es un ejecutor determinista de un `TrainConfig`. AutoML = probar varios configs, quedarse con el de mejor **validación**, y solo al final mirar el test una vez.

```text
DataBundle ──► búsqueda (grid/random) ──► TrainConfig candidato
                      │
                      ▼
              trainer_engine.train
                      │
                      ▼
         score = best_val_loss (o val_metric)
                      │
                      └──► elige el mejor config ──► evaluate_test (una vez)
```

Los probes respaldan esa capa:

| Hecho medido | Implicación para AutoML |
|---|---|
| Iris con señal: train 1.08→0.13, test acc 1.00 | Un trial bueno es distinguible de uno malo |
| Iris barajado: test acc 0.27 | El score de val/test no “inventa” señal; un tuner no debería coronar ruido |
| Early stopping con `min_delta` enorme corta en 3 épocas | Cada trial se puede acotar en tiempo |
| `hidden_layers=()` aún aprende Iris | El espacio de búsqueda puede incluir cabeza lineal |
| MNIST 3 épocas: test 0.915 vs azar 0.10 | Incluso trials cortos separan configs útiles en imagen |
| Checkpoint recarga igual | El ganador del search se puede persistir y reabrir |

## Qué buscar (Fase A, barata)

Espacio chico sobre claves que ya existen en `TrainConfig` / `presets.py`:

- `hidden_layers`: `()`, `(16,)`, `(32,)`, `(64, 32)`, `(128,)`
- `learning_rate`: `1e-3`, `1e-2`
- `dropout`: `0.0`, `0.1`, `0.25`
- `weight_decay`: `0.0`, `1e-4`
- `batch_size`: `16`, `32`, `64`

Score: `result.best_val_loss` (menor gana). En clasificación también se puede reportar `val_metric` del mejor epoch, pero la decisión debe anclarse a val, no a test.

Presupuesto orientativo: 12–20 trials × early stopping. En CPU, Iris/Wine son segundos; MNIST completo es el cuello (usar subset o pocas épocas en la búsqueda, reentrenar el ganador con el presupuesto final).

Implementación natural: `scripts/auto_tune.py` que importa `trainer_engine` y `data_manager`, sin Gradio. La UI (Integrante 3) podría más tarde exponer un botón “Auto” que llame a ese script o a la misma función.

## Fase B (después)

Successive halving / Hyperband: matar trials malos a la mitad del presupuesto. Tiene sentido cuando el grid de la Fase A ya duele en MNIST o en datasets propios grandes.

## Qué no hacer ahora

- **NAS** (inventar bloques convolucionales nuevos): rompe el contrato simple del curso y no aporta a la demo de 10 minutos.
- **Optuna u otra dependencia pesada** en el primer corte: un grid en NumPy/stdlib basta.
- **Elegir el ganador con el test**: sería leakage; los probes ya separan claramente val/test.
- **Meter el search dentro de `train`**: ensucia el rol del Integrante 2. El search es orquestación, no backprop.

## Riesgos

1. **Overfitting a validación** si hay demasiados trials y val es chico (Iris val = 15). Mitigar: pocas opciones, seed fija, y opcionalmente un segundo split o repetir con otra semilla.
2. **Costo CPU en imágenes**. Mitigar: búsqueda con `epochs` bajo + `patience` bajo; reentrenar solo el mejor.
3. **UI**: hoy Gradio manda hparams fijos. Hasta que Integrante 3 exponga “Auto”, el script de terminal es el entregable de automatización.

## Siguiente paso concreto (cuando digas implementar)

1. `scripts/auto_tune.py` con grid mínimo (≤16 trials) sobre Iris y Wine.
2. Escribe `resultados/auto_tune_<dataset>.json` con cada trial y el ganador.
3. Reentrena el ganador y llama a `metrics.evaluate_test` **una vez**.
4. No tocar firmas del motor.

## Relación con más automatización del proyecto

Elegir hparams solos es el siguiente escalón después de “tema → dataset → train”. Encaja con el harness. No sustituye un builder de datos bueno: sin señal (caso barajado) ningún search salva el accuracy. Primero datos con licencia y clases claras; luego Fase A de AutoML.
