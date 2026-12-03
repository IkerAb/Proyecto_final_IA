# Matriz balance × auto_tune (extendida)

Semilla 42. auto_tune no mezcla `none`/`balanced`.
Clf compuesto = `0.4*acc + 0.3*f1 + 0.3*min_recall`. Reg = `clip(R²,0,1)`.

| dataset | task | mode | weight | headline | composite | hparams |
|---|---|---|---|---|---:|---|
| adult | classification | fixed | none | acc=0.856 f1=0.795 min=0.648 | 0.775 | h=[64, 32] lr=0.001 drop=0.1 |
| adult | classification | auto_tune | none | acc=0.852 f1=0.783 min=0.596 | 0.755 | h=[16] lr=0.001 drop=0.0 |
| adult | classification | fixed | balanced | acc=0.808 f1=0.769 min=0.825 | 0.802 | h=[64, 32] lr=0.001 drop=0.1 |
| adult | classification | auto_tune | balanced | acc=0.806 f1=0.768 min=0.839 | 0.805 | h=[16] lr=0.001 drop=0.0 |
| car | classification | fixed | none | acc=0.988 f1=0.973 min=0.952 | 0.973 | h=[64, 32] lr=0.001 drop=0.1 |
| car | classification | auto_tune | none | acc=0.988 f1=0.973 min=0.952 | 0.973 | h=[64, 32] lr=0.01 drop=0.0 |
| car | classification | fixed | balanced | acc=0.971 f1=0.966 min=1.000 | 0.978 | h=[64, 32] lr=0.001 drop=0.1 |
| car | classification | auto_tune | balanced | acc=0.994 f1=0.996 min=1.000 | 0.996 | h=[64, 32] lr=0.01 drop=0.0 |
| dropout | classification | fixed | none | acc=0.783 f1=0.703 min=0.581 | 0.699 | h=[64, 32] lr=0.001 drop=0.1 |
| dropout | classification | auto_tune | none | acc=0.783 f1=0.703 min=0.581 | 0.699 | h=[64, 32] lr=0.001 drop=0.1 |
| dropout | classification | fixed | balanced | acc=0.749 f1=0.709 min=0.681 | 0.717 | h=[64, 32] lr=0.001 drop=0.1 |
| dropout | classification | auto_tune | balanced | acc=0.756 f1=0.711 min=0.672 | 0.717 | h=[64, 32] lr=0.001 drop=0.0 |
| air | regression | fixed | n/a | R²=0.853 RMSE=0.552 | 0.853 | h=[64, 32] lr=0.001 drop=0.1 |
| air | regression | auto_tune | n/a | R²=0.862 RMSE=0.534 | 0.862 | h=[64, 32] lr=0.01 drop=0.0 |
| credit | classification | fixed | none | acc=0.822 f1=0.689 min=0.379 | 0.649 | h=[64, 32] lr=0.001 drop=0.1 |
| credit | classification | auto_tune | none | acc=0.820 f1=0.692 min=0.394 | 0.654 | h=[16] lr=0.01 drop=0.0 |
| credit | classification | fixed | balanced | acc=0.777 f1=0.706 min=0.647 | 0.717 | h=[64, 32] lr=0.001 drop=0.1 |
| credit | classification | auto_tune | balanced | acc=0.775 f1=0.704 min=0.647 | 0.715 | h=[16] lr=0.01 drop=0.0 |

## Ganadores por dataset

- **adult**: `auto_tune` + `balanced` comp=0.805 acc=0.8057775046097111 min_rec=0.8393 (empate práctico)
- **car**: `auto_tune` + `balanced` comp=0.996 acc=0.9941860465116279 min_rec=1.0
- **dropout**: `auto_tune` + `balanced` comp=0.717 acc=0.755656108597285 min_rec=0.6720999999999999 (empate práctico)
- **air**: `auto_tune` + `n/a` comp=0.862 R²=0.8623937699044357 (empate práctico)
- **credit**: `fixed` + `balanced` comp=0.717 acc=0.7770360480640854 min_rec=0.6471 (empate práctico)

## Mejor receta global (media del compuesto)

- **auto_tune/balanced** (mean=0.808)

Medias por receta:

- `auto_tune/balanced`: 0.808
- `fixed/balanced`: 0.803
- `fixed/none`: 0.790
- `auto_tune/none`: 0.788

## Mejor receta global (solo clasificación; comparación justa)

- **auto_tune/balanced** (mean composite=0.808)

Medias clf-only:

- `auto_tune/balanced`: 0.808
- `fixed/balanced`: 0.803
- `fixed/none`: 0.774
- `auto_tune/none`: 0.770

Air (regresión): gana `auto_tune` (R² 0.853→0.862). `class_weight` no aplica.
