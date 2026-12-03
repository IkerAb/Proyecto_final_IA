# Banco custom — Adult / Car / Dropout

Regla: éxito si accuracy ≥ mayoría + 5 pp y la train_loss baja. Falla fuerte si ≥90% de predicciones caen en una sola clase.

| dataset | features | majority | acc | gap pp | F1 macro | collapse | flags | s |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `adult` | 37 | 0.759 (<=50K) | 0.808 | +4.9 | 0.769 | 0.65→<=50K | weak_vs_majority | 5.85 |
| `car` | 21 | 0.703 (unacc) | 0.971 | +26.7 | 0.966 | 0.67→unacc | — | 0.92 |
| `dropout` | 36 | 0.500 (Graduate) | 0.749 | +24.9 | 0.709 | 0.46→Graduate | — | 1.06 |

## Peores confusiones

### adult

- <=50K → >50K: 487
- >50K → <=50K: 137

Por clase (test):

| clase | precision | recall | f1 | soporte |
|---|---:|---:|---:|---:|
| <=50K | 0.935 | 0.803 | 0.864 | 2470 |
| >50K | 0.571 | 0.825 | 0.675 | 784 |

### car

- unacc → acc: 4
- unacc → good: 1

Por clase (test):

| clase | precision | recall | f1 | soporte |
|---|---:|---:|---:|---:|
| acc | 0.905 | 1.000 | 0.950 | 38 |
| good | 0.875 | 1.000 | 0.933 | 7 |
| unacc | 1.000 | 0.959 | 0.979 | 121 |
| vgood | 1.000 | 1.000 | 1.000 | 6 |

### dropout

- Graduate → Enrolled: 39
- Dropout → Enrolled: 28
- Enrolled → Graduate: 19
- Enrolled → Dropout: 12
- Dropout → Graduate: 7

Por clase (test):

| clase | precision | recall | f1 | soporte |
|---|---:|---:|---:|---:|
| Dropout | 0.856 | 0.753 | 0.801 | 142 |
| Enrolled | 0.417 | 0.608 | 0.495 | 79 |
| Graduate | 0.871 | 0.796 | 0.832 | 221 |
