"""Intake ante data_manager: revisión de todo upload, traductores y Qwen local (Ollama)."""

from intake.gate import run_intake
from intake.schema import IntakeResult, ProposedEdit, Question

__all__ = ["run_intake", "IntakeResult", "ProposedEdit", "Question"]
