"""Traductores e invariante: sin confirmación no se mutan celdas."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from intake import convert
from intake.schema import ProposedEdit
from intake.transforms import apply_dataframe_edits

FIX = Path(__file__).resolve().parent / "fixtures_intake"


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory) -> Path:
    root = Path(tmp_path_factory.mktemp("intake_fix"))
    # xlsx
    xlsx = root / "clientes.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "target": [0, 1]}).to_excel(
            writer, sheet_name="datos", index=False
        )
        pd.DataFrame({"nota": ["ignorar"]}).to_excel(writer, sheet_name="notas", index=False)
    # tsv
    (root / "tabla.tsv").write_text("a\tb\ttarget\n1\t2\tsi\n3\t4\tno\n", encoding="utf-8")
    # json
    (root / "rows.json").write_text(
        json.dumps([{"a": 1, "b": 2, "target": "si"}, {"a": 3, "b": 4, "target": "no"}]),
        encoding="utf-8",
    )
    # decimal comma csv-like txt
    (root / "euro.txt").write_text("a;b;target\n1,5;2,0;si\n3,2;4,1;no\n", encoding="utf-8")
    # images
    img_root = root / "imgs"
    (img_root / "cat").mkdir(parents=True)
    (img_root / "dog").mkdir(parents=True)
    from PIL import Image

    Image.new("L", (8, 8), color=10).save(img_root / "cat" / "c1.png")
    Image.new("L", (8, 8), color=20).save(img_root / "dog" / "d1.png")
    return root


def test_xlsx_multi_sheet_needs_sheet(fixtures: Path):
    path = fixtures / "clientes.xlsx"
    assert convert.detect_family(path) == "xlsx"
    assert convert.list_xlsx_sheets(path) == ["datos", "notas"]
    artifact, kind, log = convert.convert_to_accepted(
        path,
        family="xlsx",
        edits=[
            ProposedEdit(
                id="sheet",
                op="select_sheet",
                args={"sheet": "datos"},
                requires_confirm=False,
            )
        ],
        confirmed_ids=set(),
    )
    assert kind == "tabular"
    df = pd.read_csv(artifact)
    assert list(df.columns) == ["a", "b", "target"]
    assert len(df) == 2


def test_tsv_to_csv(fixtures: Path):
    artifact, kind, _ = convert.convert_to_accepted(fixtures / "tabla.tsv", family="tsv")
    assert kind == "tabular"
    df = pd.read_csv(artifact)
    assert df.shape == (2, 3)


def test_json_to_csv(fixtures: Path):
    artifact, kind, _ = convert.convert_to_accepted(fixtures / "rows.json", family="json")
    assert kind == "tabular"
    assert pd.read_csv(artifact)["target"].tolist() == ["si", "no"]


def test_no_mutation_without_confirm(fixtures: Path):
    df = pl.DataFrame({"a": ["1,5", "2,0"], "target": ["si", "no"]})
    edit = ProposedEdit(
        id="decimal_comma_a",
        op="replace_decimal_comma",
        args={"columns": ["a"]},
        requires_confirm=True,
    )
    out, log = apply_dataframe_edits(df, [edit], confirmed_ids=set())
    assert out["a"].to_list() == ["1,5", "2,0"]
    assert log[0]["applied"] is False

    out2, log2 = apply_dataframe_edits(df, [edit], confirmed_ids={"decimal_comma_a"})
    assert out2["a"].to_list() == ["1.5", "2.0"]
    assert log2[0]["applied"] is True


def test_image_folder_to_zip(fixtures: Path):
    artifact, kind, _ = convert.convert_to_accepted(
        fixtures / "imgs",
        family="image_folder",
        edits=[
            ProposedEdit(
                id="image_label_source",
                op="set_image_label_source",
                args={"label_source": "parent_folder"},
                requires_confirm=False,
            )
        ],
    )
    assert kind == "image"
    with zipfile.ZipFile(artifact) as zf:
        names = zf.namelist()
    assert any(n.startswith("cat/") for n in names)
    assert any(n.startswith("dog/") for n in names)
