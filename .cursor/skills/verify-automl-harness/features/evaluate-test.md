# Evaluate on test

When training finishes, the app evaluates the best checkpoint once on the held-out test split and shows metrics, optional confusion / per-class tables, and a downloadable `.pt`.

## Sub-features

- `eval-metrics` shows the headline test metric table.
- `eval-confusion` shows confusion / per-class for classification.
- `eval-checkpoint` exposes the best checkpoint file control.

## How to get to it (user POV)

- Complete a successful `Entrenar` (auto-chains into evaluate).
- Open tab `3 · Evaluación en Test`.

## Driving it with control-automl

Preconditions:

- Doctor ok.
- A train in this session finished (real engine preferred).

- **Open eval tab.** Activate `3 · Evaluación en Test`.
- **Capture.** `control-automl snapshot --path artifacts/evaluate-test/eval_tab.txt` and screenshot beside it.
- **Proof.** Text names a classification metric (accuracy / F1) or regression metric (MAE / RMSE / R²), or shows a `.pt` checkpoint control. For Iris classification, accuracy should be well above chance (~0.33) on a healthy motor.

## Gotchas

- Metrics appear only after train completes. Poll; do not treat the empty placeholder markdown as success.
- Test must be evaluated once. Re-training creates a new row in Benchmarks; that is expected.
- Regression UIs hide confusion and show the scatter instead.
