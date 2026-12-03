---
name: verify-automl-harness
description: "Drive the AutoML Harness Gradio app like a user (load data, train, evaluate test). Use when proving UI behavior for estudiantes/equipo_automl, after Gradio or training-flow changes, or when a cloud agent needs screenshots/transcripts of the real app."
---

# Verify AutoML Harness

Primary surface: Gradio web UI in `estudiantes/equipo_automl/app.py` (tabs Datos → Entrenamiento → Evaluación → Inferencia → Benchmarks). Secondary surface: CLI scripts `scripts/probar_motor.py` / `scripts/probar_csv.py` (no Gradio). Prefer the Gradio path for user-facing proof.

Put helpers on `PATH` for the run:

```bash
export PATH="/agent/repos/tmp-dad2301eaa4885aa/.cursor/skills/verify-automl-harness/helpers:$HOME/.local/bin:$PATH"
export AUTOML_VERIFY_DIR="/tmp/automl-verify-$RANDOM"
```

Requires: Python deps from `estudiantes/equipo_automl/requirements.txt` (including `gradio`), plus `playwright` with Chromium (`python3 -m playwright install chromium`).

## Launch

From any cwd:

```bash
control-automl launch --port 7847
```

Ready when `control-automl doctor` prints `"ok": true` and `http://127.0.0.1:7847` answers. The helper writes state under `$AUTOML_VERIFY_DIR/instance.json` and logs to `$AUTOML_VERIFY_DIR/gradio.log`.

Default bind is `127.0.0.1` via `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT`. Do not use port 7860 if another agent may already hold it.

Teardown:

```bash
control-automl stop
```

## Doctor

```bash
control-automl doctor
```

Checks process alive, port open, HTTP responds, and `app.py` exists. Run this first when anything looks off. Exit code 1 means do not drive.

## Drive

Feature recipes live in `features/`. Stable Gradio handles used by recipes:

- Tabs: `1 · Datos`, `2 · Entrenamiento`, `3 · Evaluación en Test`, `4 · Inferencia`, `Benchmarks`
- Buttons: `Cargar`, `Preparar datos (80 / 10 / 10)`, `Entrenar`, `Detener`, `Predecir ejemplo`
- Labels: `Dataset incluido`, `Variable a predecir`, `Capas ocultas (neuronas por capa)`
- Gradio slider number boxes: `number input for Épocas máximas`, `number input for Paciencia de Early Stopping` (avoid the twin range slider)

Harness commands:

```bash
control-automl snapshot --path <file>
control-automl screenshot --path <file>
control-automl prove-iris
```

`prove-iris` runs the mapped Iris journey end to end. Prefer ARIA role+name clicks inside helper code over coordinates.

Isolation: this checkout shares `estudiantes/equipo_automl/checkpoints/`. **Do not run two verification launches against the same checkout at once.** One instance per agent run. Refusing a second drive beats corrupting checkpoints.

## Evidence

Proof artifacts go under:

`.cursor/skills/verify-automl-harness/artifacts/<feature-id>/`

Standards:

- Exercise the Gradio path a teammate uses (tabs and buttons above), not `trainer_engine.train` alone, unless the feature file is CLI-only.
- Capture the action (prepare / train) and the resulting state (partition sizes, loss status, test metrics / `.pt` mention).
- Keep screenshots plus text dumps. Side effect for train proof: a new `.pt` under `estudiantes/equipo_automl/checkpoints/` or the download control on tab 3.
- Mocks only via `AUTOML_ENGINE=tests.fake_engine` when proving UI chrome without a real motor; say so in the artifact README. Default proof uses the real engine.

## Cleanup

```bash
control-automl stop
```

Stops only the process group recorded in `instance.json`. Does **not** delete `artifacts/`. Optional: remove `$AUTOML_VERIFY_DIR` after copying logs you need. Never `pkill -f app.py` by name.

## Helpers

| Command | Purpose |
|---|---|
| `control-automl launch [--port 7847]` | Start Gradio, wait until HTTP ready |
| `control-automl doctor` | Read-only health JSON |
| `control-automl stop` | SIGTERM the launched group |
| `control-automl snapshot --path …` | Visible body text |
| `control-automl screenshot --path …` | Full-page PNG |
| `control-automl prove-iris` | Mapped Iris load→prepare→train→eval |

Implementation: `helpers/control_automl.py` (wrapper `helpers/control-automl`).
