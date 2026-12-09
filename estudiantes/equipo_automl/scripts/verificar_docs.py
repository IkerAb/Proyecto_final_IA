"""Verificador automático de documentación viva para AutoML Harness.

Comprueba cuatro invariantes usando únicamente la librería estándar:
1. Todos los enlaces Markdown relativos en ``README.md``, ``AGENTS.md`` y ``docs/*.md`` existen en disco.
2. Cada referencia ``modulo.simbolo`` en ``docs/referencia_api.md`` existe en el AST real del proyecto.
3. La cobertura de docstrings en funciones, clases y métodos públicos es >= 90 %.
4. Los bloques ``mermaid`` en ``docs/*.md`` usan un tipo soportado y cierran correctamente.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = (
    APP_ROOT.parents[1]
    if len(APP_ROOT.parents) > 1 and (APP_ROOT.parents[1] / "AGENTS.md").is_file()
    else APP_ROOT
)
MIN_DOCSTRING_COVERAGE = 0.90

KNOWN_MODULES = {
    "app",
    "busqueda",
    "data_manager",
    "metrics",
    "presets",
    "trainer_engine",
    "ui_theme",
    "intake",
    "intake.context_loader",
    "intake.convert",
    "intake.gate",
    "intake.lectura",
    "intake.llm_client",
    "intake.schema",
    "enriquecimiento",
    "enriquecimiento.catalogos",
    "enriquecimiento.diagnostico",
    "enriquecimiento.extractor",
    "enriquecimiento.fuentes",
    "enriquecimiento.pipeline",
    "asistente",
    "asistente.acciones",
    "asistente.chat",
    "asistente.decision",
    "asistente.entrenamiento",
    "asistente.perfil",
    "asistente.preguntas_red",
    "asistente.preguntas_ui",
    "asistente.significados",
    "uso_red",
    "uso_red.biblioteca",
    "uso_red.paquete",
    "uso_red.predictor",
    "uso_red.ui",
}

MERMAID_TYPES = {
    "flowchart",
    "graph",
    "sequenceDiagram",
    "stateDiagram",
    "stateDiagram-v2",
    "classDiagram",
    "erDiagram",
    "xychart-beta",
}

_EXCLUDED_DIRS = {".venv", "tests", "scripts", "__pycache__", "modelos_guardados", "checkpoints"}
_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_SYMBOL_RE = re.compile(r"`([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*)\.([A-Za-z_][A-Za-z0-9_]*)`")


def _module_file(mod_name: str) -> Path | None:
    parts = mod_name.split(".")
    py_path = APP_ROOT.joinpath(*parts).with_suffix(".py")
    if py_path.is_file():
        return py_path
    init_path = APP_ROOT.joinpath(*parts, "__init__.py")
    if init_path.is_file():
        return init_path
    return None


def _module_exports(mod_name: str) -> set[str]:
    path = _module_file(mod_name)
    if path is None:
        return set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    exports: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exports.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    exports.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            exports.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                exports.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                exports.add(alias.asname or alias.name.split(".")[0])
    # Submódulos de un paquete (ej. uso_red.paquete) también son atributos válidos del paquete.
    if path.name == "__init__.py":
        for child in path.parent.glob("*.py"):
            if child.name != "__init__.py":
                exports.add(child.stem)
    return exports


def verificar_enlaces_markdown() -> list[str]:
    """Valida que los enlaces Markdown relativos en los documentos existan en disco."""
    errores: list[str] = []
    docs = [APP_ROOT / "README.md", *sorted((APP_ROOT / "docs").glob("*.md"))]
    if REPO_ROOT != APP_ROOT:
        for name in ("AGENTS.md", "README.md"):
            cand = REPO_ROOT / name
            if cand.is_file():
                docs.append(cand)

    for doc in docs:
        if not doc.is_file():
            errores.append(f"Falta documento esperado: {doc}")
            continue
        in_code = False
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for raw_target in _LINK_RE.findall(line):
                target = raw_target.strip().split()[0].strip("<>")
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (doc.parent / path_part).resolve()
                if not resolved.exists():
                    errores.append(f"{doc.name}:{lineno}: enlace roto '{target}'")
    return errores


def verificar_simbolos_referencia() -> list[str]:
    """Comprueba que los símbolos ``modulo.simbolo`` en ``docs/referencia_api.md`` existan en el AST."""
    ref = APP_ROOT / "docs" / "referencia_api.md"
    if not ref.is_file():
        return [f"Falta {ref}"]
    errores: list[str] = []
    cache: dict[str, set[str]] = {}
    text = ref.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for mod_name, sym in _SYMBOL_RE.findall(line):
            if sym == "py" or mod_name not in KNOWN_MODULES:
                continue
            if mod_name not in cache:
                cache[mod_name] = _module_exports(mod_name)
            if sym not in cache[mod_name]:
                errores.append(f"referencia_api.md:{lineno}: símbolo inexistente `{mod_name}.{sym}`")
    return errores


def cobertura_docstrings() -> tuple[int, int, list[str]]:
    """Calcula ``(con_docstring, total, faltantes)`` para clases, funciones y métodos públicos."""
    total = 0
    con_doc = 0
    faltantes: list[str] = []
    for path in sorted(APP_ROOT.rglob("*.py")):
        rel = path.relative_to(APP_ROOT)
        if any(part in _EXCLUDED_DIRS for part in rel.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                total += 1
                if ast.get_docstring(node):
                    con_doc += 1
                else:
                    faltantes.append(f"{rel}:{node.lineno} ({node.name})")
                if isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("_"):
                            total += 1
                            if ast.get_docstring(sub):
                                con_doc += 1
                            else:
                                faltantes.append(f"{rel}:{sub.lineno} ({node.name}.{sub.name})")
    return con_doc, total, faltantes


def verificar_mermaid() -> list[str]:
    """Verifica apertura, tipo soportado y cierre de bloques ``mermaid`` en ``docs/*.md``."""
    errores: list[str] = []
    for doc in sorted((APP_ROOT / "docs").glob("*.md")):
        lines = doc.read_text(encoding="utf-8").splitlines()
        in_mermaid = False
        start_line = 0
        checked_header = False
        for lineno, raw in enumerate(lines, start=1):
            stripped = raw.strip()
            if not in_mermaid and stripped == "```mermaid":
                in_mermaid = True
                start_line = lineno
                checked_header = False
                continue
            if in_mermaid:
                if stripped.startswith("```"):
                    if not checked_header:
                        errores.append(f"{doc.name}:{start_line}: bloque mermaid vacío")
                    in_mermaid = False
                    continue
                if stripped and not checked_header:
                    first_tok = stripped.split()[0]
                    if first_tok not in MERMAID_TYPES:
                        errores.append(f"{doc.name}:{lineno}: tipo mermaid no soportado '{first_tok}'")
                    checked_header = True
        if in_mermaid:
            errores.append(f"{doc.name}:{start_line}: bloque mermaid sin cierre")
    return errores


def verificar_todo() -> list[str]:
    """Ejecuta las cuatro comprobaciones y devuelve la lista de errores detectados."""
    errores: list[str] = []
    errores.extend(verificar_enlaces_markdown())
    errores.extend(verificar_simbolos_referencia())
    errores.extend(verificar_mermaid())
    con_doc, total, _ = cobertura_docstrings()
    ratio = (con_doc / total) if total else 1.0
    if ratio < MIN_DOCSTRING_COVERAGE:
        errores.append(
            f"Cobertura de docstrings públicos insuficiente: {con_doc}/{total} ({ratio:.1%} < {MIN_DOCSTRING_COVERAGE:.0%})"
        )
    return errores


def main() -> int:
    """Punto de entrada CLI: imprime resumen de docstrings y falla si hay errores."""
    con_doc, total, _ = cobertura_docstrings()
    errores = verificar_todo()
    pct = (100.0 * con_doc / total) if total else 100.0
    print(f"Docstrings públicos: {con_doc}/{total} ({pct:.1f}%)")
    if errores:
        for err in errores:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("DOCS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
