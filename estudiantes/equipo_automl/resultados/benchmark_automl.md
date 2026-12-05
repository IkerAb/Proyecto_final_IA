# Benchmark AutoML: fixed vs random_search vs successive_halving

Config: `trials=9`, `search_epochs=18`, `final_epochs=45`, `seeds=[42]`.
Clasificación compuesto = `0.4*acc + 0.3*f1_macro + 0.3*min_recall`. Regresión = `clip(R², 0, 1)`.

## Comparación por dataset

| Dataset | Método | Compuesto | Métricas en Test | Épocas totales | Segundos CPU | Ganador |
|---|---|---:|---|---:|---:|---|
| wine (s42) | `fixed` | 0.4545 | R2=0.455 RMSE=0.622 | 32 | 9.2s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| wine (s42) | `random` | 0.4579 | R2=0.458 RMSE=0.620 | 168 | 29.2s | `lr=8.27e-03 b=16 h=[128-64] drop=0.3 opt=sgd sched=plateau clip=1.0` |
| wine (s42) | `halving` | 0.4579 | R2=0.458 RMSE=0.620 | 109 | 21.6s | `lr=8.27e-03 b=16 h=[128-64] drop=0.3 opt=sgd sched=plateau clip=1.0` |
| car (s42) | `fixed` | 0.9299 | acc=0.971 f1=0.948 min_rec=0.857 | 45 | 8.9s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1 cw=sí` |
| car (s42) | `random` | 0.9369 | acc=0.983 f1=0.956 min_rec=0.857 | 186 | 40.7s | `lr=2.14e-02 b=128 h=[64-32] drop=0.1 BN` |
| car (s42) | `halving` | 0.9369 | acc=0.983 f1=0.956 min_rec=0.857 | 116 | 21.9s | `lr=2.14e-02 b=128 h=[64-32] drop=0.1 BN` |
| dropout (s42) | `fixed` | 0.6588 | acc=0.792 f1=0.722 min_rec=0.418 | 25 | 12.6s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| dropout (s42) | `random` | 0.6355 | acc=0.785 f1=0.705 min_rec=0.367 | 186 | 110.3s | `lr=8.54e-04 b=16 h=[128] drop=0.3 BN sched=plateau clip=1.0` |
| dropout (s42) | `halving` | 0.6588 | acc=0.792 f1=0.722 min_rec=0.418 | 114 | 200.1s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| air (s42) | `fixed` | 0.9167 | R2=0.917 RMSE=0.426 | 45 | 39.6s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| air (s42) | `random` | 0.9167 | R2=0.917 RMSE=0.426 | 194 | 132.8s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| air (s42) | `halving` | 0.9167 | R2=0.917 RMSE=0.426 | 133 | 101.8s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |
| adult (s42) | `fixed` | 0.7919 | acc=0.808 f1=0.773 min_rec=0.790 | 17 | 73.2s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1 cw=sí` |
| adult (s42) | `random` | 0.7591 | acc=0.855 f1=0.787 min_rec=0.603 | 164 | 606.1s | `lr=1.06e-02 b=128 h=[64-32] drop=0.1 sched=plateau clip=1.0` |
| adult (s42) | `halving` | 0.7716 | acc=0.858 f1=0.795 min_rec=0.633 | 101 | 1947.1s | `lr=1.00e-03 b=32 h=[64-32] drop=0.1` |

## Resumen global (calidad vs cómputo)

| Método | Compuesto medio | Épocas totales | Segundos CPU totales |
|---|---:|---:|---:|
| `fixed` | 0.7504 | 164 | 143.6s |
| `random` | 0.7412 | 898 | 919.1s |
| `halving` | 0.7484 | 573 | 2292.5s |

**Speedup `halving` vs `random`:** `0.4×` en tiempo CPU.

## Sensibilidad de hiperparámetros en Validation (sobre random search)

| Hiperparámetro | Tipo | Impacto medio | Impacto máx. |
|---|---|---:|---:|
| `hidden_layers` | categorical | 0.4110 | 0.7373 |
| `dropout` | numeric | 0.3966 | 0.5969 |
| `class_weights` | categorical | 0.3903 | 0.7652 |
| `grad_clip` | numeric | 0.3826 | 0.5434 |
| `optimizer` | categorical | 0.3253 | 0.8602 |
| `learning_rate` | numeric | 0.2833 | 0.3833 |
| `lr_scheduler` | categorical | 0.2746 | 0.4626 |
| `batch_norm` | categorical | 0.2211 | 0.3897 |
| `weight_decay` | numeric | 0.2015 | 0.4743 |
| `batch_size` | categorical | 0.1796 | 0.3994 |
