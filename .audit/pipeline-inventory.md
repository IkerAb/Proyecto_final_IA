# Pipeline inventory

Source is GitHub `IkerAb/Proyecto_final_IA`, read 2026-12-03 from `/tmp/Proyecto_final_IA`.

`main` is `c118ba497b36f47182e2d88bbaeb1b475a9b4500` (merge of pull request 6, 2026-12-02). Pull request 8 head is `e05b23186c9fa2f30b6be28f8a00969d59788ce5`. Pull request 7 head is `4e21a05a17e454094c568f772f7bcb926da4ec68`.

Regenerate the file lists with `git ls-tree -r --name-only main` and `git diff --name-status main...e05b231` inside that clone. Ignore `datasets/mnist_subset/**/*.png` when you only want modules. There are 2000 of those png files on `main`.

## Main modules

The only Gradio app is `estudiantes/equipo_automl/app.py`. `build_demo` builds one `gr.Blocks` titled AutoML Harness. Running the file calls `build_demo().queue().launch` on `127.0.0.1:7860` unless `GRADIO_SERVER_NAME` or `GRADIO_SERVER_PORT` is set.

`estudiantes/equipo_automl/Dockerfile` ends with `CMD ["python", "app.py"]` and exposes port 7860. `estudiantes/equipo_automl/docker-compose.yml` publishes that port and mounts `checkpoints/` and `resultados/`.

| Role | Path |
|---|---|
| Gradio UI | `estudiantes/equipo_automl/app.py` |
| Load, clean, split, preprocess | `estudiantes/equipo_automl/data_manager.py` |
| Train, predict, checkpoint | `estudiantes/equipo_automl/trainer_engine.py` |
| Random search | `estudiantes/equipo_automl/busqueda.py` |
| Test metrics | `estudiantes/equipo_automl/metrics.py` |
| Presets and engine import | `estudiantes/equipo_automl/presets.py` |
| Benchmark CLI | `estudiantes/equipo_automl/scripts/benchmark.py` |
| Search CLI | `estudiantes/equipo_automl/scripts/busqueda_hparams.py` |
| Rebuild bundled datasets | `estudiantes/equipo_automl/scripts/prepare_datasets.py` |
| Engine smoke CLI | `estudiantes/equipo_automl/scripts/probar_motor.py` |
| Tests | `estudiantes/equipo_automl/tests/test_app_metrics.py`, `test_data_manager.py`, `test_mejoras.py`, `test_trainer_engine.py`, `fake_engine.py` |
| CI | `.github/workflows/pruebas.yml` (pytest on Python 3.11, then `docker build`) |
| Bundled data | `datasets/iris.csv`, `datasets/winequality-red.csv`, `datasets/mnist_subset/` (200 images per digit) |
| Published benchmarks | `estudiantes/equipo_automl/resultados/benchmarks.md`, `benchmarks.json` |

`presets.load_engine` imports `trainer_engine` unless `AUTOML_ENGINE` names another module. Tests set that variable to `tests.fake_engine`.

`data_manager.BUILTIN_DATASETS` has three entries.

| Name | Kind | Target | Task |
|---|---|---|---|
| Iris | tabular | `species` | classification |
| Wine Quality (tinto) | tabular | `quality` | regression |
| MNIST (2000 imágenes) | image | none | classification |

There is no `intake/` directory on `main`.

## PR map

Open pull requests, from the GitHub pull request API on 2026-12-03.

| PR | Branch | GitHub merge | What it adds beyond current `main` |
|---|---|---|---|
| 7 | `limpieza/pesos-avisos-benchmarks` | `mergeable` false, `mergeable_state` dirty, `rebaseable` false | Class-weight cleanup and regenerated benchmarks. See below. |
| 8 | `cursor/intake-llm-fa94` | `mergeable` true, `mergeable_state` unstable | Intake layer, probe datasets, experiment scripts, Gradio control skill, smoke script, audit notes. |

`unstable` on pull request 8 is the check state, not a content conflict. At 2026-12-03 02:17 UTC the `pytest` and `docker` jobs on `e05b231` were `in_progress`. Pull request 7's own `pytest` and `docker` jobs on `4e21a05` completed with `success` on 2026-12-02. Those jobs ran while the pull request base recorded by GitHub was still `b7b389b`, which is `main` before pull request 6.

Closed pull requests 1 through 6 are already in `c118ba4`.

| PR | What landed on `main` |
|---|---|
| 1 | Harness setup, data pipeline, Gradio UI, Docker |
| 2 | PyTorch `train`, `predict`, checkpoint, merged into `setup/proyecto-base` |
| 3 | That engine brought to `main` |
| 4 | Training options, `busqueda.py`, metrics, UI, Docker, CI |
| 5 | Robust cleaning, `class_weights` on the bundle, stratified regression split |
| 6 | Pull request 5 brought to `main` |

### Pull request 7

GitHub still marks it conflicting. A local `git merge --no-ff` of `origin/limpieza/pesos-avisos-benchmarks` into `main` at `c118ba4` finished with no unmerged paths. `git merge-tree --write-tree` against both `c118ba4` and the older base `b7b389b` also exited 0. The same merge onto a tree that already contained pull request 8 also exited 0. The combined `app.py` kept `from intake import run_intake` and the `report["avisos"]` loop.

The net tree diff versus current `main` is 7 files, +71 and −83 lines. `git diff --stat main origin/limpieza/pesos-avisos-benchmarks`. The GitHub pull request page counts 9 files and +615/−107 because its history still contains merge `57f1531`, which brought in `setup/proyecto-base`. That merge's tree equals the tree of `c118ba4` (`4a051c2e`). Those files are already on `main`.

The unique commit is `4e21a05`. It does four things.

- `trainer_engine.train` uses `bundle.class_weights` when the checkbox is on. It deletes `trainer_engine._class_weights`.
- `data_manager` deletes `class_balance` and `DataBundle.__post_init__`, which used to write `report["balance"]`.
- `app.prepare_data` prints every `report["avisos"]` string. The imbalance text now says to turn on «Pesos por clase».
- `resultados/benchmarks.md` Wine row changes from RMSE 0.6913 ± 0.0215 (split 1087/136/136) to RMSE 0.6201 ± 0.0099 (split 1089/135/135). Iris and MNIST stay at accuracy 0.9333 and 0.9783.

`tests/test_mejoras.py` replaces `test_class_weights_inverse_frequency` and `test_class_balance_report` with `test_engine_uses_bundle_class_weights` and `test_imbalance_warning_reaches_the_ui`.

### Pull request 8

Five commits on top of `main`. Tip `e05b231`. API counts 59 files, +84821/−27.

| Commit | What it adds |
|---|---|
| `27a2597` | `intake/` package, Gradio wiring in `app.py`, `openpyxl==3.1.5`, `INTAKE_LLM_PROVIDER=mock` in the Dockerfile, `tests/test_intake_convert.py`, `tests/test_intake_gate.py` |
| `6798335` | Probe datasets, CLI experiment scripts, `resultados/` reports |
| `f9d66e2` | `.cursor/skills/verify-automl-harness/` |
| `e58f6a9` | `estudiantes/equipo_automl/scripts/smoke_pipeline_hoy.py` and `.audit/pipeline-restore.tsv` |
| `e05b231` | `.audit/pipeline-inventory.md` (a short sibling note, not this file) |

`intake/` files.

- `estudiantes/equipo_automl/intake/__init__.py` exports `run_intake`, `IntakeResult`, `ProposedEdit`, `Question`.
- `intake/gate.py` is `run_intake`. Status is `passthrough`, `needs_answer`, `translated`, or `rejected`.
- `intake/convert.py` detects the family and writes a CSV or a class-folder zip.
- `intake/transforms.py` applies confirmed table edits.
- `intake/llm_client.py` calls Ollama `qwen2.5:1.5b` or returns the heuristic when the provider is `mock` or Ollama is down.
- `intake/schema.py` holds the edit catalog and `IntakeResult.resolved_path`.
- `intake/context.json` is the team-editable policy. `intake/context_loader.py` loads it.

Native suffixes stay `.csv` and `.zip`. Translators named in `context.json` are `xlsx`, `tsv`, `txt`, `json`, `jsonl`, `gzip_delimited`, and `tar_images`. Image folders are accepted too. Mutating edits stay in a fixed catalog and require confirmation.

Probe datasets, not added to `BUILTIN_DATASETS`.

- `datasets/adult/`
- `datasets/air_quality/`
- `datasets/car_evaluation/`
- `datasets/credit_default/`
- `datasets/student_dropout/`
- `datasets/student_performance/`

CLI scripts added beside the ones already on `main`.

- `scripts/auto_tune.py`
- `scripts/matriz_balance_tune.py`
- `scripts/probar_banco_custom.py`
- `scripts/probar_casos.py`
- `scripts/probar_csv.py`
- `scripts/smoke_pipeline_hoy.py`

`resultados/` gains experiment writeups (`probes.md`, `viabilidad_automl.md`, `banco_custom.md`, `matriz_balance_tune.md`, `ab_class_weight.md`, `student_performance.md`, and matching JSON). They are reports. The Gradio app does not load them. The Benchmarks tab still reads only `resultados/benchmarks.md`.

The skill `.cursor/skills/verify-automl-harness/SKILL.md` drives the Gradio UI with `helpers/control-automl` and `helpers/control_automl.py`. Feature recipes are `features/load-prepare-data.md`, `train-early-stop.md`, `evaluate-test.md`, and `infer-sample.md`. One Iris artifact set is already stored under `artifacts/load-prepare-train-iris/`. The skill text tells you to put helpers on `PATH` from `/agent/repos/tmp-dad2301eaa4885aa/.cursor/skills/verify-automl-harness/helpers`. That path is a different checkout. The files in this repo live at `.cursor/skills/verify-automl-harness/helpers/`.

`smoke_pipeline_hoy.py` calls `run_intake` on `datasets/iris.csv`, then `prepare_tabular`, `trainer_engine.train` for 3 epochs with `class_weights=True`, `metrics.evaluate_test`, and `busqueda.random_search` for 2 trials. It prints `SMOKE_OK`. It does not open Gradio and it does not call `predict`.

This pass did not re-run pytest or that smoke script.

## E2E stages

On `main` the chain is upload, then prepare, then train, then eval, then infer. Búsqueda is a second train path that still ends in the same eval. Intake exists only on pull request 8, and only for uploads.

### Upload

File `estudiantes/equipo_automl/app.py`, tab `1 · Datos`.

Events `demo.load`, `load_btn.click`, and `builtin.change` call `load_source(source, builtin, upload)`, then `apply_preset`.

Builtin branch. `load_source` reads `data_manager.BUILTIN_DATASETS` and stores `raw_state` as `{kind, path, name}`. It does not call `prepare_*`.

Upload branch on `main`. `gr.File` accepts `.csv` and `.zip`. `load_source` keeps the temp path. Zip is treated as images later. Anything else is read with `data_manager.read_csv` at preview time. Preview uses `list_image_folder` or `read_csv`. `suggest_task` calls `data_manager.infer_task` when the target column changes.

Upload branch on pull request 8. `load_source` calls `intake.gate.run_intake`. `rejected` raises `gr.Error`. `needs_answer` shows the intake panel (`intake_sheet`, `intake_edits`, button Continuar intake) and stores `intake_state`. `passthrough` and `translated` call `_preview_from_path` on `IntakeResult.resolved_path`. Continuar intake calls `continue_intake`, which calls `run_intake` again with answers. Builtins never enter `run_intake`.

`prepare_data` is unchanged by pull request 8. It still calls `data_manager.prepare_images` or `prepare_tabular`.

### Prepare

Button `Preparar datos (80 / 10 / 10)` calls `prepare_data`, then `row_template`.

Images. `data_manager.prepare_images(path, image_size, seed)`. That lists the class folders, splits with ratios `(0.8, 0.1, 0.1)` stratified by label, fits `ImagePreprocessor` on train, and normalizes every split with train statistics.

Tables. `data_manager.read_csv` then `prepare_tabular`. Order inside `prepare_tabular` is drop rows with a null target, drop duplicates, drop rows that share features and disagree on the label (classification only), split before any statistic, fit `TabularPreprocessor` on train, transform train, val, and test. Regression splits are stratified by target quantiles unless `stratify_regression` is false. Default seed is 42.

Both return a `DataBundle` into `bundle_state`. `_add_diagnostics` adds `distribucion_clases`, `pesos_de_clase_sugeridos`, and `avisos`. On `main`, `prepare_data` also reads `report["balance"]` from `class_balance` and shows only that one warning.

### Train

Tab `2 · Entrenamiento`. `train_btn.click` calls `run_training`, then `evaluate`.

`run_training` builds `trainer_engine.TrainConfig` from the form plus `improvement_kwargs` (batch norm, plateau scheduler, grad clip, class weights, augment). It starts `trainer_engine.train(bundle, config, on_epoch_end, should_stop)` on a thread. Each epoch updates the loss plot. `stop_btn` calls `stop_training`, which sets the session `threading.Event`. `should_stop` is checked between epochs.

`trainer_engine.train` builds an MLP for tabular data and `_ImageCNN` for images (`build_model`). It trains on `bundle.dataloaders`, scores validation loss, writes the best checkpoint with `_save_checkpoint`, and restores those weights. It does not read `X_test`. Early stopping is `_EarlyStopping` on validation loss.

On `main`, class weights are `trainer_engine._class_weights(bundle.y_train, bundle.n_outputs)` when the checkbox is on. `DataBundle.class_weights` computes the same formula from train counts and is not what `train` uses. Pull request 7 makes `train` use `bundle.class_weights` and deletes `_class_weights`.

The returned `TrainResult` and the hyperparameter dict go to `result_state` and `hp_state`.

### Eval

`app.evaluate` calls `metrics.evaluate_test(engine(), result.model, bundle)`.

`evaluate_test` calls `engine.predict(model, bundle.X_test, bundle.task)`. Classification metrics are accuracy, macro precision, macro recall, macro F1, macro AUC, and top-3 accuracy, plus a confusion matrix. Regression metrics invert the target scaling and then report MAE, RMSE, R2, median error, and bias. The headline is accuracy or RMSE.

`evaluate` appends one row to `runs_state` and fills tab `3 · Evaluación en Test`. The checkpoint path is offered as a file download. `export_results` writes a JSON and a CSV under a temp directory.

Tab `Benchmarks` shows the session table and the text of `resultados/benchmarks.md` via `load_saved_benchmarks`. `scripts/benchmark.py` is what writes that file. The Gradio tab does not regenerate it.

### Infer

Tab `4 · Inferencia`.

`show_sample` uses `eval_state` for one test index. Images open `bundle.raw_test[idx]`. Tables show the raw feature row. Classification shows `eval_res["proba"]`.

`predict_row` runs `bundle.preprocessor.transform` on the edited row, then `engine.predict`. Regression prints `bundle.inverse_target`.

`predict_upload` is image-only. It calls `data_manager.load_images`, `preprocessor.transform`, and `engine.predict`.

`trainer_engine.load_checkpoint` is not wired to any Gradio control. Callers on `main` are `scripts/probar_motor.py` and the engine tests.

### Búsqueda

Tab `AutoML · búsqueda`. `search_btn.click` calls `run_search`, then the same `evaluate`.

`run_search` calls `busqueda.random_search`. `SEARCH_SPACE` samples learning rate on a log scale from `1e-4` to `3e-2`, batch size in {16, 32, 64, 128}, hidden layers, dropout, weight decay, batch norm, and `lr_scheduler`. Each trial calls `engine.train`. The winner is the lowest `best_val_loss` (`_better`). Test is not read. The best checkpoint is copied to `checkpoints/automl_*.pt`, the form fields are filled from the winner, and `evaluate` runs once.

`scripts/busqueda_hparams.py` is the CLI for the same function.

## Gaps

1. `main` has no intake. Uploads are CSV or zip only. xlsx, tsv, json, tar, and loose image folders are rejected by the file picker. The review step in pull request 8 is not on `main`.
2. On `main`, tab 1 shows `report["balance"]` and hides the other `avisos` from the data manager (rare classes in val or test). The trainer also recomputes class weights instead of using `bundle.class_weights`. Pull request 7 fixes both. GitHub still reports that pull request as dirty even though a local merge into `c118ba4` is clean.
3. `resultados/benchmarks.md` on `main` still has the Wine RMSE 0.691 row. The splitter on `main` is already the stratified one. The regenerated table is only on pull request 7.
4. Pull request 8's Gradio panel asks for a sheet and for edit ids. `continue_intake` forces `image_label_source` to `parent_folder` and `nested_json` to `flatten_once` when those questions are still unanswered. There is no control for `header_row`. The gate supports those questions. The UI does not.
5. `smoke_pipeline_hoy.py` never launches Gradio and never calls `predict`, `predict_row`, or `show_sample`. A green smoke does not prove the infer tab.
6. The UI cannot load a saved `.pt` back into `result_state`. `load_checkpoint` exists on the engine only.
7. Docker sets `INTAKE_LLM_PROVIDER=mock` and does not install Ollama. Without a local `qwen2.5:1.5b`, `propose_decision` uses the heuristic. That is the intended fallback, and it means the image does not exercise the LLM path.
8. Probe CSVs are not in `BUILTIN_DATASETS`. They are reachable as uploads or through `scripts/probar_csv.py`, not from the builtin dropdown.
9. The verify skill's documented `PATH` points at another workspace. The helper files are in this repo, under `.cursor/skills/verify-automl-harness/helpers/`.
10. Pull request 8 CI on `e05b231` was still running when this file was written. Do not treat `mergeable: true` as a finished green check.

## Recommended restore order

1. Keep `main` at `c118ba4` as the CSV and zip app. Do not rewrite `prepare_tabular`, `trainer_engine.train`, or `busqueda.random_search`. They already form the pipeline.
2. Merge pull request 8 after `pytest` and `docker` on `e05b231` succeed. That is the intake layer in front of uploads. It does not change `data_manager.prepare_*` or `busqueda.py`.
3. Bring over pull request 7 next, as commit `4e21a05` only. Try the GitHub merge. If the button still reports a conflict, cherry-pick `4e21a05` onto the pull request 8 tip. A local merge of that tip with pull request 8 already kept both `run_intake` and the `avisos` loop.
4. From `estudiantes/equipo_automl`, run `INTAKE_LLM_PROVIDER=mock python -m pytest -q` and `INTAKE_LLM_PROVIDER=mock python scripts/smoke_pipeline_hoy.py`. Then open `python app.py` and click through Iris (Cargar, Preparar, Entrenar, Evaluación, Predecir ejemplo) and one upload that intake must translate, such as an xlsx with two sheets.
5. Leave the probe datasets out of `BUILTIN_DATASETS` until that click-through passes. Leave pull request 7's benchmark numbers in place once `4e21a05` is applied. Do not hand-edit `benchmarks.md`.
6. This inventory does not merge either pull request.
