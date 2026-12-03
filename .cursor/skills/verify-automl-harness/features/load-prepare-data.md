# Load and prepare data

The user picks a builtin dataset or uploads a CSV/ZIP, chooses the target column and task, then prepares an 80/10/10 split with leakage-safe preprocessing before any training.

## Sub-features

- `load-builtin` loads Iris (or another builtin) via Origen = Dataset incluido.
- `load-upload` switches Origen to Subir archivo and accepts `.csv` / `.zip`.
- `prepare-split` runs Preparar datos and shows partition sizes plus a prep report.

## How to get to it (user POV)

- Open tab `1 · Datos`.
- Leave Origen on `Dataset incluido`, keep `Iris`, choose `Cargar`.
- Or set Origen to `Subir archivo`, attach a file, choose `Cargar`.
- Choose `Variable a predecir` and `Tarea` if needed, then `Preparar datos (80 / 10 / 10)`.

## Driving it with control-automl

Preconditions:

- `control-automl doctor` reports `"ok": true`.
- Tab `1 · Datos` is visible after launch (default).

- **Load Iris.** Choose `Cargar`. The preview / dataset info updates (species column available).
- **Prepare.** Choose `Preparar datos (80 / 10 / 10)`. Capture `control-automl snapshot --path artifacts/load-prepare-data/after_prepare.txt` and `control-automl screenshot --path artifacts/load-prepare-data/after_prepare.png`. The snapshot shows Train/Val/Test sizes (Iris ~120/15/15) or equivalent Spanish partition wording.
- **Proof.** Artifact text mentions the partition or prep report, not only the raw preview.

## Gotchas

- Upload ZIPs that wrap another ZIP or contain only CSVs fail the image path. Use a flat CSV for tabular uploads.
- `G3`-style integer targets with ≤20 unique values infer as classification; force `Tarea` = Regresión when the grade is continuous.
- Changing the builtin dropdown auto-triggers load; still wait for UI settle before Preparar.
