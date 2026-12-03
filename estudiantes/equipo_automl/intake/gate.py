"""Gate de intake: passthrough / needs_answer / translated / rejected.

Todo upload pasa por heurística y LLM. CSV y ZIP nativos se reescriben solo
si una edición confirmada cambia el archivo.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from intake import convert
from intake.context_loader import get_context
from intake.llm_client import propose_decision
from intake.schema import IntakeResult, ProposedEdit, Question

_ID_PAT = re.compile(r"(^id$|_id$|^uuid$)", re.I)
_TABLE_MUTATIONS = frozenset(
    {
        "replace_decimal_comma",
        "strip_unit_suffix",
        "drop_columns",
        "rename_columns",
        "drop_preamble_lines",
        "set_header_row",
    }
)
_NATIVE_BY_SUFFIX = {".csv": "csv", ".zip": "zip"}


def run_intake(
    source: str | Path,
    *,
    answers: dict[str, str] | None = None,
    confirmed_edit_ids: set[str] | None = None,
) -> IntakeResult:
    """Clasifica y, si hace falta, traduce tras respuestas/confirmaciones del usuario."""
    path = Path(source)
    answers = dict(answers or {})
    confirmed = set(confirmed_edit_ids or ())
    # answers tipo confirm_edit:<id>=yes también confirman
    for key, value in answers.items():
        if key.startswith("confirm_edit:") and str(value).lower() in {"yes", "sí", "si", "true", "1", "aprobar"}:
            confirmed.add(key.split(":", 1)[1])
        if key == "approved_edits":
            confirmed.update(x.strip() for x in str(value).split(",") if x.strip())

    if not path.exists():
        return IntakeResult(status="rejected", reason=f"No existe: {path}", source_name=path.name)

    ctx = get_context()
    max_bytes = int((ctx.get("limits") or {}).get("max_bytes") or 50 * 1024**2)
    if path.is_file() and path.stat().st_size > max_bytes:
        return IntakeResult(
            status="rejected",
            reason=f"El archivo supera el límite de {max_bytes} bytes",
            source_name=path.name,
            source_path=str(path),
        )

    family = convert.detect_family(path)
    if family not in _accepted_families(ctx):
        return IntakeResult(
            status="rejected",
            family=family,
            source_name=path.name,
            source_path=str(path),
            reason=f"No hay un traductor para {path.suffix or family}.",
            llm={"used": False, "provider": "none", "calls": 0},
        )

    summary, heuristic = _build_heuristic(path, family)
    # Incorpora respuestas ya dadas al heuristic (p. ej. sheet)
    if "sheet" in answers:
        heuristic = _inject_sheet_answer(heuristic, answers["sheet"])

    # Respuestas estructurales → confirman ops del catálogo
    if answers.get("nested_json") == "reject":
        return IntakeResult(
            status="rejected",
            family=family,
            source_name=path.name,
            source_path=str(path),
            reason="JSON anidado rechazado por el usuario.",
            answers=answers,
            llm={"used": False, "provider": "none", "calls": 0},
        )
    if answers.get("nested_json") == "flatten_once":
        confirmed.add("flatten_json_once")
    if "image_label_source" in answers:
        confirmed.add("image_label_source")
        heuristic = _inject_label_source(heuristic, answers["image_label_source"])

    decision, llm_meta = propose_decision(summary, heuristic)
    questions = [Question.from_dict(q) for q in decision.get("questions") or []]
    edits = [ProposedEdit.from_dict(e) for e in decision.get("proposed_edits") or []]
    if "image_label_source" in answers:
        for edit in edits:
            if edit.op == "set_image_label_source":
                edit.args["label_source"] = answers["image_label_source"]
                confirmed.add(edit.id)

    # Confirmar ediciones mutadoras → pregunta confirm_edits si faltan
    pending_edits = [e for e in edits if e.requires_confirm and e.id not in confirmed]
    blocking = []
    for q in questions:
        if q.id in answers:
            continue
        if q.id == "confirm_edits":
            continue
        blocking.append(q)

    if pending_edits and "confirm_edits" not in answers and not confirmed.issuperset({e.id for e in pending_edits}):
        choices = [e.id for e in pending_edits] + ["ninguna", "todas"]
        blocking.append(
            Question(
                id="confirm_edits",
                prompt="¿Qué ediciones aplico? (ids separados por coma, 'todas' o 'ninguna')\n"
                + "\n".join(f"- `{e.id}` ({e.op}): {e.preview or e.args}" for e in pending_edits),
                choices=choices,
                required=True,
            )
        )

    if blocking:
        return IntakeResult(
            status="needs_answer",
            family=family,
            source_name=path.name,
            source_path=str(path),
            questions=blocking,
            proposed_edits=edits,
            answers=answers,
            warnings=list(decision.get("warnings") or []),
            llm=llm_meta,
            suggested_target=decision.get("suggested_target"),
            suggested_task=decision.get("suggested_task"),
            suggested_exclude=list(decision.get("suggested_exclude") or []),
        )

    # Resolver confirm_edits
    if "confirm_edits" in answers:
        raw = str(answers["confirm_edits"]).strip().lower()
        if raw in {"todas", "all", "yes", "sí", "si"}:
            confirmed.update(e.id for e in edits if e.requires_confirm)
        elif raw not in {"ninguna", "none", "no"}:
            confirmed.update(x.strip() for x in answers["confirm_edits"].split(",") if x.strip())

    sheet = answers.get("sheet")
    warnings = list(decision.get("warnings") or [])
    if not _rewrites_source(family, edits, confirmed):
        return IntakeResult(
            status="passthrough",
            family=family,
            source_name=path.name,
            source_path=str(path),
            output_kind="image" if family == "zip" else "tabular",
            proposed_edits=edits,
            answers=answers,
            warnings=warnings,
            llm=llm_meta,
            suggested_target=decision.get("suggested_target"),
            suggested_task=decision.get("suggested_task"),
            suggested_exclude=list(decision.get("suggested_exclude") or []),
        )

    try:
        artifact, kind, edit_log = convert.convert_to_accepted(
            path,
            family="tar_images" if family == "image_folder" else family,
            edits=edits,
            confirmed_ids=confirmed,
            sheet=sheet,
        )
    except ValueError as exc:
        return IntakeResult(
            status="rejected",
            family=family,
            source_name=path.name,
            source_path=str(path),
            reason=str(exc),
            proposed_edits=edits,
            answers=answers,
            warnings=warnings,
            llm=llm_meta,
        )

    return IntakeResult(
        status="translated",
        family=family,
        source_name=path.name,
        source_path=str(path),
        output_kind=kind,
        output_path=str(artifact),
        proposed_edits=edits,
        answers=answers,
        warnings=warnings,
        edit_log=edit_log,
        llm=llm_meta,
        suggested_target=decision.get("suggested_target"),
        suggested_task=decision.get("suggested_task"),
        suggested_exclude=list(decision.get("suggested_exclude") or []),
    )


def _accepted_families(ctx: dict[str, Any]) -> set[str]:
    """Traductores más CSV/ZIP nativos. Esos sufijos no saltan la revisión."""
    suffixes = {str(item).lower() for item in (ctx.get("accepted_native") or [".csv", ".zip"])}
    native = {_NATIVE_BY_SUFFIX[suffix] for suffix in suffixes if suffix in _NATIVE_BY_SUFFIX}
    return set(ctx.get("translators") or []) | native | {"image_folder"}


def _edit_applies(edit: ProposedEdit, confirmed: set[str]) -> bool:
    return (not edit.requires_confirm) or edit.id in confirmed


def _rewrites_source(family: str, edits: list[ProposedEdit], confirmed: set[str]) -> bool:
    """Un CSV o ZIP nativo se queda en su ruta si ninguna edición confirmada lo cambia."""
    if family == "csv":
        return any(edit.op in _TABLE_MUTATIONS and _edit_applies(edit, confirmed) for edit in edits)
    if family == "zip":
        return any(edit.op == "set_image_label_source" and _edit_applies(edit, confirmed) for edit in edits)
    return True


def _class_counts(path: Path) -> tuple[dict[str, int], str | None]:
    try:
        from data_manager import list_image_folder
    except ImportError:
        return _walk_image_class_counts(path), None
    try:
        _paths, labels = list_image_folder(path)
    except ValueError as exc:
        # list_image_folder rechaza menos de 2 clases y, con una sola carpeta,
        # la trata como envoltorio. El recorrido recupera el conteo real.
        walked = _walk_image_class_counts(path)
        if walked:
            return walked, None
        return {}, str(exc)
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts, None


def _walk_image_class_counts(path: Path) -> dict[str, int]:
    exts = convert.IMAGE_EXTENSIONS
    counts: dict[str, int] = {}
    if path.is_file() and path.suffix.lower() == ".zip":
        import zipfile

        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                parts = Path(name).parts
                if len(parts) < 2 or Path(name).suffix.lower() not in exts:
                    continue
                label = parts[-2]
                if label.startswith(".") or label == "__MACOSX":
                    continue
                counts[label] = counts.get(label, 0) + 1
        return counts
    if path.is_dir():
        for class_dir in sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")):
            n = sum(
                1
                for img in class_dir.rglob("*")
                if img.is_file() and img.suffix.lower() in exts and not img.name.startswith(".")
            )
            if n:
                counts[class_dir.name] = n
    return counts


def _image_review(path: Path, ctx: dict[str, Any]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    min_classes = int((ctx.get("images") or {}).get("min_classes") or 2)
    ratio_limit = float((ctx.get("warnings") or {}).get("imbalance_ratio") or 10)
    counts, error = _class_counts(path)
    if error and not counts:
        text = error.lower()
        code = "few_classes" if ("clase" in text and ("2" in text or "al menos" in text)) else "image_layout"
        return {}, [{"code": code, "column": None, "detail": error}]
    warnings: list[dict[str, Any]] = []
    if len(counts) < min_classes:
        n = len(counts)
        noun = "clase" if n == 1 else "clases"
        warnings.append(
            {
                "code": "few_classes",
                "column": None,
                "detail": f"Hay {n} {noun} con imágenes; se necesitan al menos {min_classes}.",
            }
        )
        return counts, warnings
    majority = max(counts.values())
    minority = min(counts.values())
    if minority and (majority / minority) >= ratio_limit:
        warnings.append(
            {
                "code": "class_imbalance",
                "column": None,
                "detail": (
                    f"Desbalance de clases {majority}:{minority} "
                    f"(ratio {majority / minority:.1f}, umbral {ratio_limit:g})."
                ),
            }
        )
    return counts, warnings


def _inject_sheet_answer(heuristic: dict[str, Any], sheet: str) -> dict[str, Any]:
    out = dict(heuristic)
    edits = [e for e in out.get("proposed_edits") or [] if e.get("op") != "select_sheet"]
    edits.insert(
        0,
        {
            "id": "sheet",
            "op": "select_sheet",
            "args": {"sheet": sheet},
            "preview": f"Usar hoja {sheet}",
            "requires_confirm": False,
        },
    )
    questions = [q for q in out.get("questions") or [] if q.get("id") != "sheet"]
    out["proposed_edits"] = edits
    out["questions"] = questions
    return out


def _inject_label_source(heuristic: dict[str, Any], label_source: str) -> dict[str, Any]:
    out = dict(heuristic)
    edits = [e for e in out.get("proposed_edits") or [] if e.get("op") != "set_image_label_source"]
    edits.append(
        {
            "id": "image_label_source",
            "op": "set_image_label_source",
            "args": {"label_source": label_source},
            "preview": f"Etiquetas desde {label_source}",
            "requires_confirm": False,
        }
    )
    questions = [q for q in out.get("questions") or [] if q.get("id") != "image_label_source"]
    out["proposed_edits"] = edits
    out["questions"] = questions
    return out


def _build_heuristic(path: Path, family: str) -> tuple[dict[str, Any], dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    edits: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    columns: list[str] = []
    sheets: list[str] = []
    sample_rows: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}
    suggested_target = None
    suggested_exclude: list[str] = []

    ctx = get_context()
    sample_n = int((ctx.get("limits") or {}).get("sample_rows_for_llm") or 8)
    candidates = list((ctx.get("columns") or {}).get("target_candidates") or [])

    if family == "xlsx":
        sheets = convert.list_xlsx_sheets(path)
        if len(sheets) > 1:
            questions.append(
                {
                    "id": "sheet",
                    "prompt": "¿Qué hoja contiene la tabla?",
                    "choices": sheets,
                    "required": True,
                }
            )
            edits.append(
                {
                    "id": "sheet",
                    "op": "select_sheet",
                    "args": {"sheet": sheets[0]},
                    "preview": f"Propuesta inicial: {sheets[0]}",
                    "requires_confirm": True,
                }
            )
        else:
            sheet = sheets[0]
            edits.append(
                {
                    "id": "sheet",
                    "op": "select_sheet",
                    "args": {"sheet": sheet},
                    "preview": f"Única hoja: {sheet}",
                    "requires_confirm": False,
                }
            )
            df = convert.peek_dataframe(path, "xlsx", sheet=sheet, n=sample_n)
            columns, sample_rows, warnings, suggested_target, suggested_exclude, more_edits = _table_signals(
                df, candidates
            )
            edits.extend(more_edits)

    elif family in ("tsv", "txt", "gzip_delimited", "json", "jsonl"):
        if family in ("json", "jsonl"):
            df, nested = convert._load_jsonish(path, family=family)  # noqa: SLF001 — peek interno
            if nested:
                questions.append(
                    {
                        "id": "nested_json",
                        "prompt": "Hay campos anidados. ¿Aplanar un nivel (flatten_json_once)?",
                        "choices": ["flatten_once", "reject"],
                        "required": True,
                    }
                )
                edits.append(
                    {
                        "id": "flatten_json_once",
                        "op": "flatten_json_once",
                        "args": {},
                        "preview": "Aplanar un nivel de objetos anidados",
                        "requires_confirm": True,
                    }
                )
            df = df.head(sample_n)
        else:
            df = convert.peek_dataframe(path, family, n=sample_n)
        columns, sample_rows, warnings, suggested_target, suggested_exclude, more_edits = _table_signals(
            df, candidates
        )
        edits.extend(more_edits)

    elif family == "csv":
        df = convert.peek_dataframe(path, "csv", n=sample_n)
        columns, sample_rows, warnings, suggested_target, suggested_exclude, more_edits = _table_signals(
            df, candidates
        )
        edits.extend(more_edits)

    elif family in ("tar_images", "image_folder", "zip"):
        if family in ("zip", "image_folder"):
            class_counts, image_warnings = _image_review(path, ctx)
            warnings.extend(image_warnings)
        if family != "zip":
            questions.append(
                {
                    "id": "image_label_source",
                    "prompt": "¿Cómo se obtienen las etiquetas de clase?",
                    "choices": list((ctx.get("images") or {}).get("label_sources") or ["parent_folder"]),
                    "required": True,
                }
            )
            edits.append(
                {
                    "id": "image_label_source",
                    "op": "set_image_label_source",
                    "args": {"label_source": "parent_folder"},
                    "preview": "Usar carpeta padre como clase",
                    "requires_confirm": True,
                }
            )

    summary = {
        "family": family,
        "source_name": path.name,
        "columns": columns,
        "sheets": sheets,
        "sample_rows": sample_rows,
    }
    if class_counts:
        summary["class_counts"] = class_counts
    heuristic = {
        "questions": questions,
        "proposed_edits": edits,
        "warnings": warnings,
        "suggested_target": suggested_target,
        "suggested_task": None,
        "suggested_exclude": suggested_exclude,
    }
    return summary, heuristic


def _table_signals(
    df: pd.DataFrame,
    target_candidates: list[str],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], str | None, list[str], list[dict[str, Any]]]:
    columns = [str(c) for c in df.columns]
    sample_rows = df.head(8).astype(object).where(pd.notnull(df.head(8)), None).to_dict(orient="records")
    warnings: list[dict[str, Any]] = []
    edits: list[dict[str, Any]] = []
    exclude: list[str] = []

    for col in columns:
        if _ID_PAT.search(col):
            warnings.append(
                {
                    "code": "possible_id",
                    "column": col,
                    "detail": f"«{col}» parece un identificador. Puedes excluirla en Datos.",
                }
            )
            exclude.append(col)
        series = df[col].astype(str)
        if series.str.contains(r"^\d+,\d+$", regex=True, na=False).any():
            edits.append(
                {
                    "id": f"decimal_comma_{col}",
                    "op": "replace_decimal_comma",
                    "args": {"columns": [col]},
                    "preview": f"Convertir comas decimales en «{col}»",
                    "requires_confirm": True,
                }
            )
        if series.str.contains(r"^\s*\d+(?:[.,]\d+)?\s*[a-zA-Z%°]+", regex=True, na=False).any():
            edits.append(
                {
                    "id": f"strip_unit_{col}",
                    "op": "strip_unit_suffix",
                    "args": {"columns": [col]},
                    "preview": f"Quitar sufijo de unidad en «{col}»",
                    "requires_confirm": True,
                }
            )
        null_frac = float(df[col].isna().mean()) if len(df) else 0.0
        if null_frac >= 0.5:
            warnings.append(
                {
                    "code": "high_nulls",
                    "column": col,
                    "detail": f"«{col}» tiene {null_frac:.0%} nulos en la muestra.",
                }
            )

    suggested_target = None
    for name in target_candidates:
        if name in columns:
            suggested_target = name
            break
    if suggested_target is None and columns:
        suggested_target = columns[-1]

    return columns, sample_rows, warnings, suggested_target, exclude, edits
