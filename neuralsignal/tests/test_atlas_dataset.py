import json

import pytest

from neuralsignal.atlas.dataset import build, build_rows, correctness, load_examples


def test_dataset_roundtrip_and_reproducibility(tmp_path):
    path = tmp_path / "prompts.jsonl"
    manifest = build(path, per_category=4)
    examples = load_examples(path)
    assert manifest["rows"] == 64
    assert len(manifest["categories"]) == 9
    assert [e.to_row() for e in examples] == build_rows(4)
    assert all(e.output == "" for e in examples)
    assert build_rows(4) == build_rows(4)
    with pytest.raises(FileExistsError):
        build(path, 4)


@pytest.mark.parametrize("text,expected", [("Final Answer: 42", True), ("#### 42", True),
    ("42", True), ("Final Answer: 43", False), ("I tried 42 things", False), ("4,2", False)])
def test_numeric_correctness(text, expected):
    assert correctness(text, {"scoring": "numeric", "reference_answer": "42"})["correct"] is expected


def test_exact_and_unscored():
    assert correctness("Final Answer: PARIS.", {"scoring": "exact", "reference_answer": "Paris"})["correct"]
    assert correctness("anything", {"scoring": "unscored"})["correct"] is None


def test_loader_rejects_duplicate_and_answer_leakage(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = build_rows(1)[0]
    path.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_examples(path)
    row["output"] = "leaked answer"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="reference answers"):
        load_examples(path)
