# Student Performance — primer dataset custom

Fuente: ZIP anidado (`student.zip` → CSVs UCI). Objetivo `G3` (nota final 0–20).

## Hallazgo de carga

- `infer_task(G3)` → **classification** (18 valores distintos ≤ 20). Para nota continua forzamos **regression**.
- El ZIP subido envuelve otro ZIP: `prepare_dataset(.zip)` iría por imágenes y fallaría. Usar el CSV.
- `G1`/`G2` son notas parciales: con ellas el problema es fácil; sin ellas mide el harness de verdad.

## Resultados

| run | task | exclude | features | best_ep | best_val_loss | test | s |
|---|---|---|---:|---:|---:|---|---:|
| `mat_reg_with_grades` | regression | — | 58 | 25 | 0.1726 | RMSE=1.821 · MAE=1.178 · R²=0.872 | 0.89 |
| `mat_reg_no_partial` | regression | G1,G2 | 56 | 6 | 0.6907 | RMSE=4.923 · MAE=4.044 · R²=0.063 | 0.12 |
| `por_reg_no_partial` | regression | G1,G2 | 56 | 28 | 0.7614 | RMSE=3.724 · MAE=2.531 · R²=-0.036 | 0.39 |
| `mat_clf_no_partial` | classification | G1,G2 | 56 | 18 | 2.5622 | acc=0.216 · F1=0.088 | 0.22 |

## Lectura rápida

- Con G1/G2 el RMSE baja fuerte: el modelo casi solo lee las notas parciales.
- Sin G1/G2 (Math y Portuguese) el error sube: ahí sí hay que aprender de contexto socioeconómico/hábitos.
- Clasificar G3 en ~18 clases sin G1/G2 es duro con 395 filas; accuracy baja vs azar mejorado — preferir regresión para la demo.
