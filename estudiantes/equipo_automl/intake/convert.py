"""Traductores deterministas: familias conocidas → CSV o ZIP <clase>/<imagen>."""

from __future__ import annotations

import gzip
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from intake.schema import ProposedEdit
from intake.transforms import apply_dataframe_edits

Family = Literal[
    "csv",
    "zip",
    "xlsx",
    "tsv",
    "txt",
    "json",
    "jsonl",
    "gzip_delimited",
    "tar_images",
    "image_folder",
    "unknown",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def detect_family(path: Path) -> Family:
    path = Path(path)
    if path.is_dir():
        return "image_folder"
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".zip":
        return "zip"
    if suffix == ".xlsx":
        return "xlsx"
    if suffix == ".tsv":
        return "tsv"
    if suffix in {".txt", ".dat"}:
        return "txt"
    if suffix == ".json":
        return "json"
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".gz":
        return "gzip_delimited"
    if suffix in {".tar", ".tgz"} or path.name.endswith(".tar.gz"):
        return "tar_images"
    return "unknown"


def workdir() -> Path:
    root = Path(tempfile.mkdtemp(prefix="automl_intake_"))
    return root


def convert_to_accepted(
    path: Path,
    *,
    family: Family | None = None,
    edits: list[ProposedEdit] | None = None,
    confirmed_ids: set[str] | None = None,
    sheet: str | None = None,
    dest_dir: Path | None = None,
) -> tuple[Path, Literal["tabular", "image"], list[dict[str, Any]]]:
    """Devuelve (artifact_path, kind, edit_log). No llama al LLM."""
    path = Path(path)
    family = family or detect_family(path)
    edits = edits or []
    confirmed = confirmed_ids if confirmed_ids is not None else {e.id for e in edits if not e.requires_confirm}
    # select_sheet / set_image_label_source se leen de edits confirmados
    for edit in edits:
        if edit.requires_confirm and edit.id not in confirmed:
            continue
        if edit.op == "select_sheet" and sheet is None:
            sheet = edit.args.get("sheet")
        if edit.op == "reject_file":
            raise ValueError(edit.args.get("reason") or "Archivo rechazado por el usuario")

    out_dir = Path(dest_dir) if dest_dir else workdir()
    out_dir.mkdir(parents=True, exist_ok=True)

    if family == "csv":
        artifact, log = convert_native_csv(path, edits=edits, confirmed_ids=confirmed, dest_dir=out_dir)
        return artifact, "tabular", log

    if family == "zip":
        label_source = _confirmed_label_source(edits, confirmed)
        if label_source is None:
            return path, "image", []
        artifact = out_dir / f"{path.stem}.zip"
        _pack_images(path, artifact, label_source=label_source)
        return artifact, "image", [{"op": "pack_images", "applied": True, "label_source": label_source}]

    if family == "xlsx":
        df, log = _load_xlsx(path, sheet=sheet, edits=edits, confirmed=confirmed)
        artifact = out_dir / f"{path.stem}.csv"
        df.to_csv(artifact, index=False)
        return artifact, "tabular", log

    if family in ("tsv", "txt", "gzip_delimited"):
        df = _load_delimited(path, family=family)
        df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
        artifact = out_dir / f"{path.stem}.csv"
        df.to_csv(artifact, index=False)
        return artifact, "tabular", log

    if family in ("json", "jsonl"):
        df, nested = _load_jsonish(path, family=family)
        if nested and not _confirmed(edits, confirmed, "flatten_json_once"):
            raise ValueError("JSON anidado: confirma flatten_json_once o rechaza el archivo")
        if nested:
            df = _flatten_once(df)
        df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
        artifact = out_dir / f"{path.stem}.csv"
        df.to_csv(artifact, index=False)
        return artifact, "tabular", log

    if family in ("tar_images", "image_folder"):
        label_source = _confirmed_label_source(edits, confirmed) or "parent_folder"
        artifact = out_dir / f"{path.stem or 'images'}.zip"
        _pack_images(path, artifact, label_source=label_source)
        return artifact, "image", [{"op": "pack_images", "applied": True, "label_source": label_source}]

    raise ValueError(f"No hay traductor para familia {family}")


def list_xlsx_sheets(path: Path) -> list[str]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def peek_dataframe(path: Path, family: Family, *, sheet: str | None = None, n: int = 8) -> pd.DataFrame:
    if family == "xlsx":
        sheets = list_xlsx_sheets(path)
        use = sheet or (sheets[0] if len(sheets) == 1 else None)
        if use is None:
            raise ValueError("xlsx con varias hojas: indica sheet")
        return pd.read_excel(path, sheet_name=use, engine="openpyxl").head(n)
    if family in ("tsv", "txt", "gzip_delimited"):
        return _load_delimited(path, family=family).head(n)
    if family in ("json", "jsonl"):
        df, _ = _load_jsonish(path, family=family)
        return df.head(n)
    if family == "csv":
        return read_native_csv(path).head(n)
    raise ValueError(f"peek no soporta familia {family}")


def read_native_csv(path: Path) -> pd.DataFrame:
    """Misma lectura para el vistazo del gate y para aplicar ediciones confirmadas."""
    return pd.read_csv(path)


def convert_native_csv(
    path: Path,
    *,
    edits: list[ProposedEdit],
    confirmed_ids: set[str],
    dest_dir: Path,
) -> tuple[Path, list[dict[str, Any]]]:
    """Carga un CSV nativo, aplica solo ediciones confirmadas y escribe un CSV temporal."""
    df = read_native_csv(path)
    df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed_ids)
    dest_dir.mkdir(parents=True, exist_ok=True)
    artifact = dest_dir / f"{Path(path).stem}.csv"
    df.to_csv(artifact, index=False)
    return artifact, log


def _confirmed_label_source(edits: list[ProposedEdit], confirmed: set[str]) -> str | None:
    for edit in edits:
        if edit.op != "set_image_label_source":
            continue
        if edit.requires_confirm and edit.id not in confirmed:
            continue
        return str(edit.args.get("label_source") or "parent_folder")
    return None


def _confirmed(edits: list[ProposedEdit], confirmed: set[str], op: str) -> bool:
    for edit in edits:
        if edit.op == op and (not edit.requires_confirm or edit.id in confirmed):
            return True
    return False


def _load_xlsx(
    path: Path,
    *,
    sheet: str | None,
    edits: list[ProposedEdit],
    confirmed: set[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    sheets = list_xlsx_sheets(path)
    if sheet is None:
        for edit in edits:
            if edit.op == "select_sheet" and (not edit.requires_confirm or edit.id in confirmed):
                sheet = str(edit.args.get("sheet"))
                break
    if sheet is None:
        if len(sheets) == 1:
            sheet = sheets[0]
        else:
            raise ValueError(f"xlsx con varias hojas {sheets}: hace falta select_sheet")
    if sheet not in sheets:
        raise ValueError(f"hoja inexistente: {sheet}")
    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
    log.insert(0, {"op": "select_sheet", "applied": True, "sheet": sheet})
    return df, log


def _load_delimited(path: Path, *, family: Family) -> pd.DataFrame:
    if family == "gzip_delimited":
        raw = gzip.open(path, "rt", encoding="utf-8", errors="replace").read()
    else:
        raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    # Quita preámbulo # y sep= sin mutar celdas de datos.
    while lines and (lines[0].lstrip().startswith("#") or lines[0].lstrip().lower().startswith("sep=")):
        lines = lines[1:]
    text = "\n".join(lines)
    sep = "\t" if family == "tsv" else None
    return pd.read_csv(io.StringIO(text), sep=sep, engine="python")


def _load_jsonish(path: Path, *, family: Family) -> tuple[pd.DataFrame, bool]:
    if family == "jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            # un objeto → una fila; o {"data": [...]}
            if all(not isinstance(v, (dict, list)) for v in payload.values()):
                rows = [payload]
            elif "data" in payload and isinstance(payload["data"], list):
                rows = payload["data"]
            else:
                rows = [payload]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ValueError("JSON raíz no es objeto ni lista")
    nested = any(isinstance(v, (dict, list)) for row in rows if isinstance(row, dict) for v in row.values())
    if nested:
        # Materializa como strings JSON para no inventar columnas hasta flatten confirmado.
        flat_rows = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("cada fila JSON debe ser un objeto")
            flat_rows.append(
                {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
            )
        return pd.DataFrame(flat_rows), True
    return pd.DataFrame(rows), False


def _flatten_once(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        base: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, str) and value[:1] in "{[":
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    base[str(key)] = value
                    continue
                if isinstance(parsed, dict):
                    for sub_k, sub_v in parsed.items():
                        if isinstance(sub_v, (dict, list)):
                            base[f"{key}.{sub_k}"] = json.dumps(sub_v, ensure_ascii=False)
                        else:
                            base[f"{key}.{sub_k}"] = sub_v
                else:
                    base[str(key)] = value
            else:
                base[str(key)] = value
        records.append(base)
    return pd.DataFrame(records)


def _pack_images(source: Path, dest_zip: Path, *, label_source: str) -> None:
    source = Path(source)
    staging = dest_zip.parent / f"_img_{dest_zip.stem}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    if source.is_file() and (source.suffix.lower() in {".tar"} or source.name.endswith(".tar.gz") or source.suffix.lower() == ".tgz"):
        import tarfile

        with tarfile.open(source, "r:*") as tar:
            tar.extractall(staging)
        root = staging
    elif source.is_dir():
        root = source
    elif source.is_file() and source.suffix.lower() == ".zip":
        from data_manager import extract_zip

        extract_zip(source, staging)
        root = staging
    else:
        raise ValueError(f"fuente de imágenes no soportada: {source}")

    # Normaliza a <clase>/<archivo>
    packed = dest_zip.parent / f"_packed_{dest_zip.stem}"
    if packed.exists():
        shutil.rmtree(packed)
    packed.mkdir()

    if label_source == "parent_folder":
        class_dirs = [p for p in root.rglob("*") if p.is_dir() and any(
            c.is_file() and c.suffix.lower() in IMAGE_EXTENSIONS for c in p.iterdir()
        )]
        # Prefer immediate children with images
        immediate = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
        candidates = immediate or class_dirs
        written = 0
        for class_dir in candidates:
            images = [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if not images:
                continue
            target_dir = packed / class_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for img in images:
                shutil.copy2(img, target_dir / img.name)
                written += 1
        if written == 0:
            raise ValueError("No encontré imágenes con estructura <clase>/<imagen>")
    elif label_source == "filename_prefix":
        images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            raise ValueError("No encontré imágenes")
        for img in images:
            label = img.stem.split("_")[0] if "_" in img.stem else img.stem
            target_dir = packed / label
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, target_dir / img.name)
    else:
        raise ValueError(f"label_source no soportado aún: {label_source}")

    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in packed.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(packed).as_posix())
