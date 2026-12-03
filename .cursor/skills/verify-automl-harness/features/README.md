# AutoML Harness verification map

Maintained source for verifying user-facing behavior of AutoML Harness. Read this index before driving, then open the matching feature file.

## Baseline preconditions

- Launch with `control-automl launch --port 7847` and export `AUTOML_VERIFY_DIR` to a disposable directory.
- Run `control-automl doctor` and require `"ok": true`.
- Work from the Gradio tabs in Spanish labels (`1 · Datos`, …).
- Never drive an instance this run did not start.
- Do not start a second Gradio against the same checkout while one verification instance is alive (shared `checkpoints/`).

## Driving conventions

- Start every recipe from a freshly loaded page unless preconditions say otherwise.
- Prefer role + accessible name (`button` named `Entrenar`) over CSS or coordinates.
- Treat helper commands as literal.
- Capture text dumps and screenshots under `.cursor/skills/verify-automl-harness/artifacts/<feature-id>/`.
- After mutations (train), confirm side effects (metrics text and/or `.pt`), not only that a spinner finished.

## Proof and skip reporting

- Capture the user action and the resulting state.
- UI proof includes a text snapshot and a screenshot with the app title or tab labels visible.
- Report an unreachable path with the unmet precondition. Do not claim another entry point covered it.

## Feature entry contract

Each feature file uses H1, one summary paragraph, then exactly these H2s: `Sub-features`, `How to get to it (user POV)`, `Driving it with control-automl`, `Gotchas`.

## Features

- [Load and prepare data](./load-prepare-data.md) — builtin Iris load, prepare 80/10/10, partition report.
- [Train with early stopping](./train-early-stop.md) — short train on prepared Iris, live status / stop.
- [Evaluate on test](./evaluate-test.md) — metrics after train, confusion or regression table, checkpoint.
- [Infer on a test example](./infer-sample.md) — predict one test row after evaluation.
