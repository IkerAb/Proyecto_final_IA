"""Traductores deterministas: familias conocidas → CSV o ZIP <clase>/<imagen>. Tablas con polars."""

from __future__ import annotations

import atexit
import gzip
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal

import polars as pl

from intake import lectura
from intake.schema import ProposedEdit
from intake.transforms import apply_dataframe_edits

Family = Literal[
    "csv",
    "zip",
    "zip_tabular",
    "xlsx",
    "tsv",
    "texto",
    "json",
    "jsonl",
    "gzip_delimited",
    "tar_images",
    "image_folder",
    "numbers",
    "unknown",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}

# Formatos que no se pueden leer sin una librería extra: el gate explica cómo exportarlos.
EXPORT_HINTS = {
    "numbers": "es un archivo de Apple Numbers{disfraz}. Ábrelo en Numbers y usa Archivo → Exportar a → CSV "
               "(o Excel) y súbelo de nuevo.",
    ".xls": "es un Excel antiguo (.xls). Ábrelo y guárdalo como .xlsx o CSV.",
    ".ods": "es una hoja de LibreOffice (.ods). Guárdala como .xlsx o CSV.",
    ".parquet": "es Parquet. Expórtalo a CSV (por ejemplo, df.write_csv en polars).",
    ".pdf": "es un PDF: no tiene una tabla legible. Exporta la tabla original a CSV o Excel.",
}


def detect_family(path: Path) -> Family:
    """Familia por extensión y, cuando la extensión engaña, por contenido (Numbers con nombre .csv,
    un ZIP que trae una tabla en vez de imágenes, un texto con extensión desconocida)."""
    path = Path(path)
    if path.is_dir():
        return "image_folder"
    suffix = path.suffix.lower()
    if suffix == ".numbers" or es_numbers(path):
        return "numbers"
    if suffix == ".csv":
        return "csv"
    if suffix == ".zip":
        return "zip_tabular" if (not _zip_tiene_imagenes(path) and lectura.tabla_en_zip(path)) else "zip"
    if suffix == ".xlsx":
        return "xlsx"
    if suffix == ".tsv":
        return "tsv"
    if suffix == ".json":
        return "json"
    if suffix == ".jsonl":
        return "jsonl"
    if suffix in {".tar", ".tgz"} or path.name.lower().endswith(".tar.gz"):
        return "tar_images"
    if suffix == ".gz":
        return "gzip_delimited"
    if suffix in lectura.TEXT_SUFFIXES or (suffix not in EXPORT_HINTS and lectura.es_texto(path)):
        return "texto"
    return "unknown"


def es_numbers(path: Path) -> bool:
    """Un documento de Numbers es un ZIP con ``Index/Document.iwa`` (aunque se llame .csv)."""
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as zf:
        return any(n.startswith("Index/") and n.endswith(".iwa") for n in zf.namelist())


def _zip_tiene_imagenes(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return any(Path(n).suffix.lower() in IMAGE_EXTENSIONS for n in zf.namelist())
    except zipfile.BadZipFile:
        return False


_TEMP_DIRS: list[Path] = []


def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


def workdir() -> Path:
    """Crea un directorio temporal para normalizar archivos convertidos por intake."""
    root = Path(tempfile.mkdtemp(prefix="automl_intake_"))
    _TEMP_DIRS.append(root)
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

    if family in ("texto", "zip_tabular"):
        df, receta = _load_with_recipe(path, edits=edits, confirmed=confirmed)
        df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
        log.insert(0, {"op": "read_text_table", "applied": True, "receta": receta.to_dict()})
        return _write_csv(df, out_dir / f"{path.stem}.csv"), "tabular", log

    if family == "xlsx":
        df, log = _load_xlsx(path, sheet=sheet, edits=edits, confirmed=confirmed)
        return _write_csv(df, out_dir / f"{path.stem}.csv"), "tabular", log

    if family in ("tsv", "gzip_delimited"):
        df = _load_delimited(path, family=family)
        df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
        stem = path.name[: -len(".gz")] if family == "gzip_delimited" else path.name
        return _write_csv(df, out_dir / f"{Path(stem).stem}.csv"), "tabular", log

    if family in ("json", "jsonl"):
        df, nested = _load_jsonish(path, family=family)
        if nested and not _confirmed(edits, confirmed, "flatten_json_once"):
            raise ValueError("JSON anidado: confirma flatten_json_once o rechaza el archivo")
        if nested:
            df = _flatten_once(df)
        df, log = apply_dataframe_edits(df, edits, confirmed_ids=confirmed)
        return _write_csv(df, out_dir / f"{path.stem}.csv"), "tabular", log

    if family in ("tar_images", "image_folder"):
        label_source = _confirmed_label_source(edits, confirmed) or "parent_folder"
        artifact = out_dir / f"{path.stem or 'images'}.zip"
        _pack_images(path, artifact, label_source=label_source)
        return artifact, "image", [{"op": "pack_images", "applied": True, "label_source": label_source}]

    raise ValueError(f"No hay traductor para familia {family}")


def list_xlsx_sheets(path: Path) -> list[str]:
    """Lista los nombres de hojas disponibles en un libro Excel ``.xlsx``."""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def peek_dataframe(path: Path, family: Family, *, sheet: str | None = None, n: int = 8) -> pl.DataFrame:
    """Lee una muestra rápida de las primeras ``n`` filas para inspección de intake."""
    if family == "xlsx":
        sheets = list_xlsx_sheets(path)
        use = sheet or (sheets[0] if len(sheets) == 1 else None)
        if use is None:
            raise ValueError("xlsx con varias hojas: indica sheet")
        return _read_sheet(path, use).head(n)
    if family in ("tsv", "gzip_delimited"):
        return _load_delimited(path, family=family).head(n)
    if family in ("json", "jsonl"):
        df, _ = _load_jsonish(path, family=family)
        return df.head(n)
    if family == "csv":
        return read_native_csv(path).head(n)
    raise ValueError(f"peek no soporta familia {family}")


def read_native_csv(path: Path) -> pl.DataFrame:
    """Misma lectura para el vistazo del gate, para aplicar ediciones confirmadas y (por usar la
    misma detección de separador y encabezado) para la carga final en ``data_manager.read_csv``."""
    texto = lectura.leer_texto(path)
    if texto is None:
        raise ValueError("El archivo no es texto: no parece un CSV.")
    return lectura.leer(texto, lectura.receta_csv_nativa(texto))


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
    return _write_csv(df, dest_dir / f"{Path(path).stem}.csv"), log


def text_source(path: Path, family: Family, *, sheet: str | None = None) -> tuple[str, str | None, str | None]:
    """``(texto, documentacion, miembro)`` de un archivo de texto o de un ZIP con una tabla."""
    if family == "zip_tabular":
        found = lectura.tabla_en_zip(path, miembro=sheet)
        if not found:
            raise ValueError("El ZIP no trae una tabla de texto.")
        miembro, desc = found
        texto = lectura.leer_miembro(path, miembro)
        if texto is None:
            raise ValueError(f"«{miembro}» dentro del ZIP no es texto.")
        return texto, (lectura.leer_miembro(path, desc) if desc else None), miembro
    texto = lectura.leer_texto(path)
    if texto is None:
        raise ValueError("El archivo no es texto.")
    return texto, None, None


def _load_with_recipe(
    path: Path, *, edits: list[ProposedEdit], confirmed: set[str]
) -> tuple[pl.DataFrame, lectura.Receta]:
    edit = next((e for e in edits if e.op == "read_text_table"), None)
    if edit is None:
        raise ValueError("Falta decidir cómo leer el archivo (read_text_table).")
    if edit.requires_confirm and edit.id not in confirmed:
        raise ValueError(f"No confirmaste cómo leer el archivo: {edit.preview or 'lectura propuesta'}")
    receta = lectura.Receta.from_dict(edit.args.get("receta") or {})
    miembro = edit.args.get("miembro")
    texto = lectura.leer_miembro(path, miembro) if miembro else lectura.leer_texto(path)
    if texto is None:
        raise ValueError("El archivo no es texto.")
    return lectura.leer(texto, receta), receta


def _write_csv(df: pl.DataFrame, artifact: Path) -> Path:
    df.write_csv(artifact)
    return artifact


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


def _read_sheet(path: Path, sheet: str) -> pl.DataFrame:
    try:
        return pl.read_excel(path, sheet_name=sheet, engine="openpyxl", infer_schema_length=None)
    except pl.exceptions.NoDataError as exc:
        raise ValueError(f"La hoja «{sheet}» está vacía") from exc


def _load_xlsx(
    path: Path,
    *,
    sheet: str | None,
    edits: list[ProposedEdit],
    confirmed: set[str],
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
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
    df, log = apply_dataframe_edits(_read_sheet(path, sheet), edits, confirmed_ids=confirmed)
    log.insert(0, {"op": "select_sheet", "applied": True, "sheet": sheet})
    return df, log


def _load_delimited(path: Path, *, family: Family) -> pl.DataFrame:
    if family == "gzip_delimited":
        with gzip.open(path, "rb") as fh:
            texto = lectura.decodificar(fh.read())
    else:
        texto = lectura.leer_texto(path)
    if texto is None:
        raise ValueError("El archivo no es texto.")
    # Quita preámbulo # y sep= sin mutar celdas de datos.
    lineas = texto.splitlines()
    while lineas and (lineas[0].lstrip().startswith("#") or lineas[0].lstrip().lower().startswith("sep=")):
        lineas = lineas[1:]
    texto = "\n".join(lineas)
    receta = lectura.receta_csv_nativa(texto)
    if family == "tsv":
        receta.separador = "tab"
    return lectura.leer(texto, receta)


def _load_jsonish(path: Path, *, family: Family) -> tuple[pl.DataFrame, bool]:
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
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("cada fila JSON debe ser un objeto")
    nested = any(isinstance(v, (dict, list)) for row in rows for v in row.values())
    if nested:
        # Materializa como strings JSON para no inventar columnas hasta flatten confirmado.
        rows = [
            {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
            for row in rows
        ]
    return pl.from_dicts(rows, infer_schema_length=None, strict=False), nested


def _flatten_once(df: pl.DataFrame) -> pl.DataFrame:
    records = []
    for row in df.iter_rows(named=True):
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
    return pl.from_dicts(records, infer_schema_length=None, strict=False)


def _extract_tar_safe(source: Path, staging: Path) -> None:
    import tarfile

    root = staging.resolve()
    with tarfile.open(source, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Ruta no permitida dentro del archivo tar: {member.name}")
            target = (staging / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Ruta no permitida dentro del archivo tar: {member.name}")
        try:
            tar.extractall(staging, filter="data")
        except TypeError:
            tar.extractall(staging, members=members)


def _pack_images(source: Path, dest_zip: Path, *, label_source: str) -> None:
    source = Path(source)
    staging = dest_zip.parent / f"_img_{dest_zip.stem}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    if source.is_file() and (source.suffix.lower() in {".tar"} or source.name.endswith(".tar.gz") or source.suffix.lower() == ".tgz"):
        _extract_tar_safe(source, staging)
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
