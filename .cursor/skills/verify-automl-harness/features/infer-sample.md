# Infer on a test example

After evaluation, the user inspects one test example’s prediction (tabular row or image) with class probabilities when the task is classification.

## Sub-features

- `infer-index` predicts a chosen test index.
- `infer-random` picks a random test example.
- `infer-upload-image` predicts a user image on image datasets only.

## How to get to it (user POV)

- Finish train + eval.
- Open tab `4 · Inferencia`.
- Set `Índice del ejemplo de Test`, choose `Predecir ejemplo` or `Ejemplo aleatorio`.
- For MNIST-style bundles, optionally use `Probar con una imagen propia`.

## Driving it with control-automl

Preconditions:

- Doctor ok.
- Eval state exists from a completed train in this session (Iris tabular is enough).

- **Open infer tab.** Activate `4 · Inferencia`.
- **Predict.** Choose `Predecir ejemplo` with index `0`.
- **Proof.** Snapshot + screenshot under `artifacts/infer-sample/` show a predicted label or probability block, and for tabular Iris a features table.

## Gotchas

- Without a prior eval, the tab stays empty. Fail the journey with that reason; do not skip to calling `predict` from Python.
- Image upload accordion only applies when `bundle.kind` is image.
