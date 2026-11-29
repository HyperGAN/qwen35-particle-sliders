import json

import pytest

from qwen35_sliders.data import prepare_gsm, read_splits


def test_prepare_gsm_fills_splits_with_distinct_questions(tmp_path):
    source = tmp_path / "gsm.jsonl"
    questions = ["How many apples?", "How many apples?", "How many  apples?",
                 "How many pears?", "How many plums?"]
    source.write_text("".join(json.dumps({"question": text, "answer": "One. #### 1"}) + "\n"
                              for text in questions))
    path = tmp_path / "splits.json"
    splits = prepare_gsm(source, path, train=1, dev=1, calibration=1)
    names = ("train", "dev", "calibration")
    assert read_splits(path, names) == {name: splits[name] for name in names}
    assert {" ".join(splits[name][0]["prompt"].split()) for name in names} == {
        "How many apples?", "How many pears?", "How many plums?"}
    with pytest.raises(ValueError, match="Insufficient distinct"):
        prepare_gsm(source, tmp_path / "short.json", train=2, dev=1, calibration=1)
    assert not (tmp_path / "short.json").exists()


@pytest.mark.parametrize("source,destination", [("train", "dev"), ("train", "calibration"),
                                                ("dev", "calibration")])
def test_read_splits_rejects_reused_question_in_custom_data(tmp_path, source, destination):
    splits = {name: [dict(prompt=name, reasoning="Count them.", answer="1", source="fixture")]
              for name in ("train", "dev", "calibration")}
    splits[source][0]["prompt"] = "  Count the apples."
    splits[destination][0]["prompt"] = "Count  the apples.\n"
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(splits))
    with pytest.raises(ValueError, match=f"shared between {source} and {destination}"):
        read_splits(path, ("train", "dev", "calibration"))
