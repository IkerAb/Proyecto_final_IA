# Experimentos 2026-12-02 (Integrante 2)

Incluye datasets custom, reportes A/B y matrices usados hoy, más scripts de sonda.

**Importante:** en Origin el motor usa `TrainConfig.class_weight` (`none`/`balanced`).
En este repo del equipo el contrato es `class_weights: bool` (y el PR de pesos usa `bundle.class_weights`).
Los scripts `auto_tune.py` / `matriz_balance_tune.py` pueden requerir ajuste fino al API del equipo;
los `.md`/`.json` documentan lo medido hoy. El módulo `intake/` sí está alineado a este `main`.
