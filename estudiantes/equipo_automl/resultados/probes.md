# Probes del motor

Corridos con `python3 scripts/probar_casos.py`.
Sin Gradio. El test solo se evalúa al final de cada caso con señal; no elige hiperparámetros.

**Resumen:** 9/9 PASS.

| Caso | Resultado | Detalle | Segundos |
|---|---|---|---|
| Iris (señal) | PASS | train 1.0724→0.1344; test acc=1.000 F1=1.000; mejor época 12 | 0.68 |
| Wine (regresión) | PASS | train 0.7293→0.5618; test MAE=0.544 RMSE=0.719 R²=0.226 | 0.09 |
| MNIST CNN (3 épocas) | PASS | épocas=3; train 1.7073→0.3359; test acc=0.915 (azar≈0.10) | 0.44 |
| Iris etiquetas barajadas | PASS | test acc=0.267 (umbral <0.60); train 1.1087→1.0514 | 0.04 |
| Early stopping | PASS | épocas=3; best=1; stopped_early=True; is_best=[True, False, False] | 0.02 |
| should_stop | PASS | épocas=1; callbacks=1; stopped_early=True | 0.01 |
| Una sola clase (error) | PASS | ValueError (bloquea el train): No encontré imágenes con estructura <clase>/<imagen>. | 0.00 |
| hidden_layers=() | PASS | head lineal; train 0.8402→0.4045; test acc=1.000 | 0.04 |
| Checkpoint reload | PASS | allclose=True; best_epoch blob=8 result=8; preproc=tabular | 0.04 |

## Lectura

- Iris y `hidden_layers=()` muestran que, con señal, la pérdida baja y el test queda lejos del azar.
- Wine confirma el camino de regresión (métricas en escala original vía `inverse_target`).
- MNIST (pocas épocas) solo exige que la CNN corra y beat al azar 1/10.
- Etiquetas barajadas: misma red, sin señal útil; el accuracy de test no se “resuelve”.
- Early stopping / `should_stop` / una sola clase / checkpoint cubren los bordes del contrato.
