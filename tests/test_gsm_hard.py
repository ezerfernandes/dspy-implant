"""The GSM-Hard task (dspy_implant.gsm_hard): download, splits and metric. No model, no network."""

import hashlib
import json

import dspy
import pytest

from dspy_implant import gsm_hard

ROWS = [{"input": f"Question {i}: how many?", "code": "def solution(): ...", "target": float(t)}
        for i, t in enumerate([5, -673649, 14053029.666666666, 3244047.0999999996, 2.5, 1379135, 7, 8, 9, 10])]
RAW = "".join(json.dumps(r) + "\n" for r in ROWS).encode()


class Response:
    def __init__(self, raw):
        self.raw = raw

    def read(self):
        return self.raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def served(monkeypatch):
    """Serve RAW as the pinned file and count the downloads."""
    calls = []

    def urlopen(url, timeout):
        calls.append((url, timeout))
        return Response(RAW)

    monkeypatch.setattr(gsm_hard.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gsm_hard, "SHA256", hashlib.sha256(RAW).hexdigest())
    return calls


def test_the_file_downloads_once_at_the_pinned_revision(tmp_path, served):
    assert gsm_hard.load_rows(tmp_path) == ROWS
    assert gsm_hard.load_rows(tmp_path) == ROWS
    assert served == [(gsm_hard.URL, 60)]
    assert gsm_hard.REVISION in gsm_hard.URL
    assert (tmp_path / gsm_hard.FILE).read_bytes() == RAW


def test_a_download_with_another_digest_is_refused(tmp_path, served, monkeypatch):
    monkeypatch.setattr(gsm_hard, "SHA256", "0" * 64)
    with pytest.raises(ValueError, match="expected 0000"):
        gsm_hard.load_rows(tmp_path)
    assert not list(tmp_path.iterdir())  # nothing is cached


def test_the_cache_folder_defaults_to_the_implant_cache(tmp_path, served, monkeypatch):
    monkeypatch.setenv("DSPY_IMPLANT_CACHE", str(tmp_path / "cache"))
    gsm_hard.load_rows()
    assert (tmp_path / "cache" / gsm_hard.FILE).exists()


def test_splits_are_seeded_disjoint_and_bounded(tmp_path, served):
    train, val = gsm_hard.make_splits(6, 4, seed=1, cache_dir=tmp_path)
    questions = [ex.question for ex in train + val]
    assert (len(train), len(val), len(set(questions))) == (6, 4, 10)
    assert [ex.question for ex in gsm_hard.make_splits(6, 4, seed=1, cache_dir=tmp_path)[1]] == [ex.question for ex in val]
    assert [ex.question for ex in gsm_hard.make_splits(6, 4, seed=2, cache_dir=tmp_path)[0]] != [ex.question for ex in train]
    assert all(list(ex.inputs().keys()) == ["question"] for ex in train + val)
    with pytest.raises(ValueError, match="GSM-Hard has 10 rows"):
        gsm_hard.make_splits(6, 5, cache_dir=tmp_path)


def test_examples_keep_the_target_and_write_it_as_a_person_would():
    ex = gsm_hard.example({"input": "q", "target": 3244047.0999999996})
    assert (ex.answer, ex.target) == ("3244047.1", 3244047.0999999996)
    assert [gsm_hard.format_number(x) for x in (1379135.0, -673649.0, 14053029.666666666, 2.5, 3.0001)] == [
        "1379135", "-673649", "14053029.67", "2.5", "3"]


@pytest.mark.parametrize(("target", "answer", "score"), [
    (1379135.0, "1379135", 1.0), (1379135.0, "The answer is 1,379,135.", 1.0), (1379135.0, "1379135.00", 1.0), (1379135.0, "1379136", 0.0),
    (-673649.0, "−673649", 1.0), (-673649.0, "673649", 0.0),
    (14053029.666666666, "14053029.67", 1.0), (14053029.666666666, "14053029.666", 1.0), (14053029.666666666, "14053029.7", 0.0),
    (14053029.666666666, "14053030", 0.0), (3244047.0999999996, "3244047.1", 1.0), (3244047.0999999996, "3244047.10", 1.0),
    (12.3333333, "12.33", 1.0), (12.3333333, "12.3", 0.0), (2.5, "2.5 dollars", 1.0), (2.5, "", 0.0), (2.5, None, 0.0),
])
def test_the_metric_reads_the_last_number_within_two_decimals(target, answer, score):
    ex = gsm_hard.example({"input": "q", "target": target})
    got = gsm_hard.metric(ex, dspy.Prediction(answer=answer))
    assert got.score == score
    if score:
        assert got.feedback == f"Correct: the answer is {ex.answer}."
    else:
        assert got.feedback.startswith(f"Wrong: the correct answer is {ex.answer}, but the answer field gave ")


def test_the_metric_falls_back_to_the_answer_label_without_a_target():
    ex = dspy.Example(question="q", answer="12").with_inputs("question")
    assert gsm_hard.metric(ex, dspy.Prediction(answer="12")).score == 1.0
