# Experimentos 2026-12-02 (Integrante 2)

Incluye datasets custom, reportes A/B y matrices usados hoy, más scripts de sonda.

**Contrato de pesos:** el motor del equipo usa `TrainConfig.class_weights: bool`.
Los scripts `auto_tune.py` y `matriz_balance_tune.py` siguen reportando el eje
`none` / `balanced` en JSON/MD, y lo mapean a `class_weights=False|True` al construir
`TrainConfig`. Los `.md`/`.json` documentan lo medido el 2026-12-02.
El módulo `intake/` está alineado a este árbol.
