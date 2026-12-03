# Pipeline inventory — IkerAb/Proyecto_final_IA (2026-12-02/03)

## Done predicate
Gradio AutoML path works on the restored tree: upload → intake → prepare → train → eval → infer → AutoML búsqueda. Proven by pytest on that tree plus a short live smoke.

## Main (merged PRs 1–6)
| Stage | Module | File |
|---|---|---|
| UI | Gradio tabs 1–4 + AutoML | `estudiantes/equipo_automl/app.py` |
| Data | load/prepare tabular+images | `data_manager.py` |
| Train | MLP/CNN, early stop, `class_weights: bool` | `trainer_engine.py` |
| Search | random search | `busqueda.py` |
| Metrics | test eval | `metrics.py` |
| Presets | dataset presets | `presets.py` |
| Docker/CI | compose + GHA | `Dockerfile`, `.github/workflows/` |

## Open PRs
| PR | Branch | State | Role |
|---|---|---|---|
| #8 | `cursor/intake-llm-fa94` | MERGEABLE, pytest+docker green | Intake LLM + today's experiments/skills |
| #7 | `limpieza/pesos-avisos-benchmarks` | CONFLICTING | Pesos/avisos cleanup — do not merge blindly |

## E2E on PR #8
`upload → intake/ (all formats) → data_manager.prepare_* → trainer_engine.train → metrics.evaluate_test → infer; parallel AutoML tab → busqueda.random_search`

## Gaps
1. Origin cloud project missing `busqueda.py`, `scripts/busqueda_hparams.py`, `tests/test_mejoras.py`.
2. Origin `TrainConfig.class_weight` (none|balanced) ≠ team `class_weights` (bool).
3. Origin `app.py` lacks AutoML búsqueda tab wiring present on GH.
4. PR #7 conflicts with main; not required for today's pipeline once #8 is the tip.

## Restore order
1. Use GH `cursor/intake-llm-fa94` as the complete tree.
2. Sync Origin `estudiantes/equipo_automl` to that tree.
3. Run pytest; smoke Gradio load+prepare+train on Iris.
4. Push Origin; leave GH PR #8 as the team delivery (already open, CI green).
