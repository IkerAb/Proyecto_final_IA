"""Gate de intake con provider mock (sin Ollama)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from intake.context_loader import load_context
from intake.gate import run_intake


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("INTAKE_LLM_PROVIDER", "mock")


def _class_zip(path: Path, counts: dict[str, int]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for label, n in counts.items():
            for i in range(n):
                zf.writestr(f"{label}/img{i}.png", b"png")
    return path


def test_context_json_loads():
    ctx = load_context()
    assert ctx["version"] == 1
    assert "qwen2.5:1.5b" in ctx["llm"]["model"]
    assert ctx["accepted_native"] == [".csv", ".zip"]
    assert "skip_suffixes" not in ctx
    assert "revis" in ctx["accepted_native_note"].lower()


def test_csv_passthrough(tmp_path: Path):
    path = tmp_path / "iris.csv"
    path.write_text("a,b,target\n1,2,si\n3,4,no\n", encoding="utf-8")
    result = run_intake(path)
    assert result.status == "passthrough"
    assert result.llm.get("provider") == "mock"
    assert result.llm.get("used") is True
    assert not result.questions
    assert result.output_kind == "tabular"
    assert result.resolved_path() == path


def test_csv_decimal_comma_needs_answer(tmp_path: Path):
    path = tmp_path / "euro.csv"
    original = 'a,b,target\n"1,5","2,0",si\n"3,2","4,1",no\n'
    path.write_text(original, encoding="utf-8")
    first = run_intake(path)
    assert first.status == "needs_answer"
    assert first.llm.get("provider") == "mock"
    assert first.llm.get("used") is True
    ids = [e.id for e in first.proposed_edits if e.op == "replace_decimal_comma"]
    assert ids

    declined = run_intake(path, answers={"confirm_edits": "ninguna"})
    assert declined.status == "passthrough"
    assert declined.resolved_path() == path
    assert path.read_text(encoding="utf-8") == original

    approved = run_intake(path, answers={"confirm_edits": ",".join(ids)})
    assert approved.status == "translated"
    assert approved.resolved_path() != path
    df = pd.read_csv(approved.output_path)
    assert df["a"].tolist() == [1.5, 3.2]
    assert df["b"].tolist() == [2.0, 4.1]
    assert path.read_text(encoding="utf-8") == original


def test_zip_review_passthrough(tmp_path: Path):
    path = _class_zip(tmp_path / "imgs.zip", {"cat": 1, "dog": 1})
    result = run_intake(path)
    assert result.status == "passthrough"
    assert result.llm.get("provider") == "mock"
    assert result.llm.get("used") is True
    assert result.output_kind == "image"
    assert result.resolved_path() == path
    assert not result.questions
    assert not any(w.get("code") in {"few_classes", "class_imbalance"} for w in result.warnings)


def test_zip_one_class_warns(tmp_path: Path):
    path = _class_zip(tmp_path / "one.zip", {"cat": 2})
    result = run_intake(path)
    assert result.status == "passthrough"
    assert result.resolved_path() == path
    assert result.llm.get("provider") == "mock"
    assert any(w.get("code") == "few_classes" for w in result.warnings)


def test_zip_imbalance_warns(tmp_path: Path):
    path = _class_zip(tmp_path / "skew.zip", {"cat": 1, "dog": 11})
    result = run_intake(path)
    assert result.status == "passthrough"
    assert result.resolved_path() == path
    assert any(w.get("code") == "class_imbalance" for w in result.warnings)


def test_zip_repack_when_label_confirmed(tmp_path: Path):
    path = _class_zip(tmp_path / "imgs.zip", {"cat": 1, "dog": 1})
    result = run_intake(path, answers={"image_label_source": "parent_folder"})
    assert result.status == "translated"
    assert result.output_kind == "image"
    resolved = result.resolved_path()
    assert resolved is not None and resolved != path
    with zipfile.ZipFile(resolved) as zf:
        names = zf.namelist()
    assert any(name.startswith("cat/") for name in names)
    assert any(name.startswith("dog/") for name in names)


def test_image_dir_is_reviewed(tmp_path: Path):
    root = tmp_path / "imgs"
    (root / "cat").mkdir(parents=True)
    (root / "dog").mkdir(parents=True)
    (root / "cat" / "a.png").write_bytes(b"png")
    (root / "dog" / "b.png").write_bytes(b"png")
    first = run_intake(root)
    assert first.llm.get("provider") == "mock"
    assert first.llm.get("used") is True
    assert first.status == "needs_answer"
    assert any(q.id == "image_label_source" for q in first.questions)

    done = run_intake(root, answers={"image_label_source": "parent_folder"})
    assert done.status == "translated"
    assert done.output_kind == "image"
    assert done.resolved_path() != root


def test_pdf_rejected(tmp_path: Path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    result = run_intake(path)
    assert result.status == "rejected"
    assert "traductor" in (result.reason or "").lower()


def test_xlsx_needs_sheet_then_translates(tmp_path: Path):
    path = tmp_path / "multi.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1], "b": [2], "target": ["si"]}).to_excel(writer, sheet_name="datos", index=False)
        pd.DataFrame({"x": [9]}).to_excel(writer, sheet_name="notas", index=False)

    first = run_intake(path)
    assert first.status == "needs_answer"
    assert any(q.id == "sheet" for q in first.questions)

    second = run_intake(path, answers={"sheet": "datos", "confirm_edits": "ninguna"})
    assert second.status == "translated"
    assert second.output_kind == "tabular"
    df = pd.read_csv(second.output_path)
    assert list(df.columns) == ["a", "b", "target"]


def test_decimal_comma_only_after_confirm(tmp_path: Path):
    path = tmp_path / "euro.txt"
    path.write_text("a;b;target\n1,5;2,0;si\n3,2;4,1;no\n", encoding="utf-8")
    first = run_intake(path)
    # Puede pedir confirm_edits si detectó comas decimales
    if first.status == "needs_answer":
        ids = [e.id for e in first.proposed_edits if e.op == "replace_decimal_comma"]
        assert ids
        approved = ",".join(ids)
        second = run_intake(path, answers={"confirm_edits": approved})
        assert second.status == "translated"
        df = pd.read_csv(second.output_path)
        assert df["a"].tolist() == [1.5, 3.2]
    else:
        assert first.status == "translated"
