| Dataset | Tarea | Train/Val/Test | Semillas | Épocas (mejor) | Early stop | Métricas en Test |
|---|---|---|---|---|---|---|
| Iris | classification | 117/15/15 | 3 | 54.7 (39.7) | sí | accuracy 0.9333 ± 0.0 · f1_macro 0.9327 ± 0.0 |
| Wine Quality (tinto) | regression | 1087/136/136 | 3 | 42.3 (32.3) | sí | mae 0.5391 ± 0.0153 · rmse 0.6913 ± 0.0215 · r2 0.3471 ± 0.0877 |
| MNIST (2000 imágenes) | classification | 1600/200/200 | 3 | 39.7 (34.3) | no | accuracy 0.9783 ± 0.0024 · f1_macro 0.9784 ± 0.0024 |

Con varias semillas: media ± desviación estándar; épocas = promedio.
