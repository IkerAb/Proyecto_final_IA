# A/B class_weight: none vs balanced

Misma semilla 42, mismos hparams; solo cambia `class_weight`.

| dataset | mode | acc | F1 macro | recall macro | gap pp | minority recall* |
|---|---|---:|---:|---:|---:|---:|
| adult | `none` | 0.856 | 0.795 | 0.785 | +9.6 | 0.648 |
| adult | `balanced` | 0.808 | 0.769 | 0.814 | +4.9 | 0.825 |
| car | `none` | 0.988 | 0.973 | 0.962 | +28.5 | 0.952 |
| car | `balanced` | 0.971 | 0.966 | 0.990 | +26.7 | 1.000 |
| dropout | `none` | 0.783 | 0.703 | 0.695 | +28.3 | 0.581 |
| dropout | `balanced` | 0.749 | 0.709 | 0.719 | +24.9 | 0.681 |

\* minority recall = media de recall de clases distintas a la mayoritaria del test.

## Deltas (balanced − none)

| dataset | Δacc | ΔF1 macro | Δrecall macro | Δ minority recall | por clase (Δrecall) |
|---|---:|---:|---:|---:|---|
| adult | -0.047 | -0.026 | +0.029 | +0.177 | <=50K -0.119, >50K +0.177 |
| car | -0.017 | -0.008 | +0.027 | +0.048 | acc +0.000, good +0.143, unacc -0.033, vgood +0.000 |
| dropout | -0.034 | +0.006 | +0.024 | +0.099 | Dropout -0.042, Enrolled +0.241, Graduate -0.127 |
