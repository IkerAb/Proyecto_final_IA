# Regresión externa tras `class_weight=balanced` (default)

Comparación del banco custom **antes** (CE sin pesos, corrida previa) vs **después**
(default `TrainConfig.class_weight="balanced"`). Misma semilla 42. No es un test
unitario: solo documenta el efecto genérico del balanceo en tablas reales.

| dataset | métrica | antes | después |
|---|---|---:|---:|
| Adult | acc | 0.856 | 0.808 |
| Adult | recall `>50K` | 0.648 | ~0.825 (137 FN vs 276) |
| Adult | gap vs mayoría (pp) | +9.6 | +4.9 |
| Car | acc | 0.988 | 0.971 |
| Dropout | acc | 0.783 | 0.749 |
| Dropout | recall `Enrolled` | 0.367 | sube (menos Enrolled→Graduate; más confusiones hacia Enrolled) |

Lectura: el default balanced **no maximiza accuracy**; mueve error hacia la
mayoría y recupera minoría. Eso es el comportamiento genérico esperado de CE
ponderada, no un ajuste a estos CSV.
