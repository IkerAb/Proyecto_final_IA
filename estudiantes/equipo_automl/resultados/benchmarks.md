| Dataset | Tarea | Train/Val/Test | Semillas | Épocas (mejor) | Early stop | Métricas en Test |
|---|---|---|---|---|---|---|
| Iris | classification | 117/15/15 | 3 | 54.7 (39.7) | sí | accuracy 0.9333 ± 0.0 · f1_macro 0.9327 ± 0.0 |
| Wine Quality (tinto) | regression | 1089/135/135 | 3 | 37.7 (27.7) | sí | mae 0.4775 ± 0.0145 · rmse 0.6201 ± 0.0099 · r2 0.3853 ± 0.093 |
| MNIST (2000 imágenes) | classification | 1600/200/200 | 3 | 39.7 (34.3) | no | accuracy 0.9783 ± 0.0024 · f1_macro 0.9784 ± 0.0024 |

Con varias semillas: media ± desviación estándar; épocas = promedio.
