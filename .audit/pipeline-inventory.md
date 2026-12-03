# Pipeline inventory — IkerAb/Proyecto_final_IA (updated after restore)

## Done predicate
Script smoke covers intake → prepare → train → eval → infer → busqueda on Iris with mock LLM.
Gradio boot is HTTP 200 only, not a click tour. GH PR #8 tip must have pytest+docker green.

## Tip (2026-12-03)
| Tree | Ref |
|---|---|
| GitHub PR #8 `cursor/intake-llm-fa94` | `289fdda` (includes intake, smoke, header guard, tune script map, cherry-pick `4e21a05`) |
| Origin `main` | same `estudiantes/equipo_automl` modules (optional noise: `resultados/auto_tune_iris.json`) |
| Team `main` | `c118ba4` (PRs 1–6). PR #8 not merged yet. PR #7 still CONFLICTING on GitHub |

## E2E stages (PR #8 tip)
`upload → intake/ → data_manager.prepare_* → trainer_engine.train (bundle.class_weights) → metrics.evaluate_test → predict/infer; AutoML tab → busqueda.random_search`

## Modules
| Stage | File |
|---|---|
| UI | `estudiantes/equipo_automl/app.py` |
| Intake | `intake/` |
| Data | `data_manager.py` |
| Train | `trainer_engine.py` |
| Search | `busqueda.py` |
| Metrics | `metrics.py` |
| Smoke | `scripts/smoke_pipeline_hoy.py` |

## Open decisions
- Merge PR #8 to team `main` when the team wants it.
- PR #7 unique commit `4e21a05` is already on PR #8 tip; closing or rebasing PR #7 is a team call.
- Gradio click-through (upload → train → search tab) still not automated.
