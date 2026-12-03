# Train with early stopping

After data is prepared, the user sets hyperparameters, starts training, watches Train vs Val loss, and can stop early. Training uses the real PyTorch engine unless `AUTOML_ENGINE` points at the fake module.

## Sub-features

- `train-start` starts `Entrenar` with short epoch budget for verification.
- `train-status` shows status markdown / loss plot updates.
- `train-stop` hits `Detener` on a longer run when needed.

## How to get to it (user POV)

- Finish prepare on tab `1 · Datos`.
- Open tab `2 · Entrenamiento`.
- Set `Épocas máximas` and `Paciencia de Early Stopping`, then `Entrenar`.
- Optional: `Detener` while a run is in progress.

## Driving it with control-automl

Preconditions:

- Doctor ok.
- Iris (or another set) already prepared in this session (see load-prepare-data).

- **Open train tab.** Activate tab `2 · Entrenamiento`.
- **Short budget.** Fill `number input for Épocas máximas` with `8` and the matching patience number input (not the range slider twin) so the run finishes under two minutes on CPU.
- **Train.** Choose `Entrenar`. Wait until status mentions the best epoch or early stopping, or until tab 3 populates (train chains into evaluate).
- **Proof.** `artifacts/train-early-stop/after_train.png` plus text dump show decreasing train loss or a “mejor época” / early-stop line. A new `.pt` under `estudiantes/equipo_automl/checkpoints/` is supporting evidence.

Convenience: `control-automl prove-iris` covers prepare + this train + evaluate in one shot; still file artifacts under the feature ids you claim.

## Gotchas

- Without prepare, Entrenar fails or no-ops. Snapshot the prepare tab first.
- Fake engine (`AUTOML_ENGINE=tests.fake_engine`) proves chrome only. Say that in the artifact if used.
- Do not require the full preset epoch count (100) for verification.
