"""Tipos del borde de intake (antes de data_manager)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Status = Literal["passthrough", "needs_answer", "translated", "rejected"]
OutputKind = Literal["tabular", "image"]
CatalogOp = Literal[
    "select_sheet",
    "set_header_row",
    "replace_decimal_comma",
    "strip_unit_suffix",
    "drop_columns",
    "rename_columns",
    "drop_preamble_lines",
    "flatten_json_once",
    "set_image_label_source",
    "reject_file",
    "read_text_table",
]

EDIT_CATALOG: frozenset[str] = frozenset(
    {
        "select_sheet",
        "set_header_row",
        "replace_decimal_comma",
        "strip_unit_suffix",
        "drop_columns",
        "rename_columns",
        "drop_preamble_lines",
        "flatten_json_once",
        "set_image_label_source",
        "reject_file",
        "read_text_table",
    }
)


@dataclass
class ProposedEdit:
    """Edición estructurada sugerida por intake antes de convertir el archivo."""

    id: str
    op: str
    args: dict[str, Any] = field(default_factory=dict)
    preview: str = ""
    requires_confirm: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serializa la edición propuesta a diccionario."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProposedEdit":
        """Valida ``op`` contra ``EDIT_CATALOG`` y construye un ``ProposedEdit``."""
        op = str(raw.get("op", ""))
        if op not in EDIT_CATALOG:
            raise ValueError(f"op fuera del catálogo: {op}")
        return cls(
            id=str(raw.get("id") or op),
            op=op,
            args=dict(raw.get("args") or {}),
            preview=str(raw.get("preview") or ""),
            requires_confirm=bool(raw.get("requires_confirm", True)),
        )


@dataclass
class Question:
    """Pregunta interactiva formulada por intake al usuario cuando requiere confirmación."""

    id: str
    prompt: str
    choices: list[str] = field(default_factory=list)
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serializa la pregunta a diccionario."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Question":
        """Reconstruye una pregunta desde un diccionario serializado."""
        return cls(
            id=str(raw["id"]),
            prompt=str(raw.get("prompt") or raw["id"]),
            choices=[str(c) for c in (raw.get("choices") or [])],
            required=bool(raw.get("required", True)),
        )


@dataclass
class IntakeResult:
    """Resultado completo del pipeline de validación y traducción de entrada (intake)."""

    status: Status
    family: str = "unknown"
    source_name: str = ""
    source_path: str | None = None
    output_kind: OutputKind | None = None
    output_path: str | None = None
    questions: list[Question] = field(default_factory=list)
    proposed_edits: list[ProposedEdit] = field(default_factory=list)
    answers: dict[str, str] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    edit_log: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    llm: dict[str, Any] = field(default_factory=dict)
    suggested_target: str | None = None
    suggested_task: str | None = None
    suggested_exclude: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resultado de intake completo a diccionario."""
        return {
            "status": self.status,
            "family": self.family,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "output_kind": self.output_kind,
            "output_path": self.output_path,
            "questions": [q.to_dict() for q in self.questions],
            "proposed_edits": [e.to_dict() for e in self.proposed_edits],
            "answers": dict(self.answers),
            "warnings": list(self.warnings),
            "edit_log": list(self.edit_log),
            "reason": self.reason,
            "llm": dict(self.llm),
            "suggested_target": self.suggested_target,
            "suggested_task": self.suggested_task,
            "suggested_exclude": list(self.suggested_exclude),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "IntakeResult":
        """Reconstruye un ``IntakeResult`` desde un diccionario."""
        return cls(
            status=raw["status"],
            family=str(raw.get("family") or "unknown"),
            source_name=str(raw.get("source_name") or ""),
            source_path=raw.get("source_path"),
            output_kind=raw.get("output_kind"),
            output_path=raw.get("output_path"),
            questions=[Question.from_dict(q) for q in (raw.get("questions") or [])],
            proposed_edits=[ProposedEdit.from_dict(e) for e in (raw.get("proposed_edits") or [])],
            answers=dict(raw.get("answers") or {}),
            warnings=list(raw.get("warnings") or []),
            edit_log=list(raw.get("edit_log") or []),
            reason=raw.get("reason"),
            llm=dict(raw.get("llm") or {}),
            suggested_target=raw.get("suggested_target"),
            suggested_task=raw.get("suggested_task"),
            suggested_exclude=list(raw.get("suggested_exclude") or []),
        )

    def resolved_path(self) -> Path | None:
        """Devuelve la ruta lista para preparar datos (original o traducida)."""
        if self.status == "passthrough" and self.source_path:
            return Path(self.source_path)
        if self.status == "translated" and self.output_path:
            return Path(self.output_path)
        return None
