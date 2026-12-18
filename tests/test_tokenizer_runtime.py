"""Runtime tokenizer check against a tokenizer.json built in the test (works with tokenizers < 1 and >= 1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thaki_model_doctor import check_tokenizer_runtime
from thaki_model_doctor.cli import main

tokenizers = pytest.importorskip("tokenizers")


def _write(d: Path, truncation: int | None, mpe: int = 64) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers

    t = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    d.mkdir(parents=True, exist_ok=True)
    t.save(str(d / "tokenizer.json"))
    if truncation is not None:  # edit the saved JSON: identical on both API generations
        obj = json.loads((d / "tokenizer.json").read_text())
        obj["truncation"] = {"direction": "Right", "max_length": truncation, "strategy": "LongestFirst", "stride": 0}
        (d / "tokenizer.json").write_text(json.dumps(obj))
    (d / "config.json").write_text(json.dumps({"max_position_embeddings": mpe}))
    return d


def test_truncation_matches(tmp_path: Path) -> None:
    r = check_tokenizer_runtime(_write(tmp_path / "a", 32), eval_max_length=32)
    assert r.status == "pass", r.evidence
    assert r.metrics["encoded_length_of_probe"] == 32
    assert r.metrics["tokenizers_version"] == tokenizers.__version__


def test_truncation_differs_from_eval(tmp_path: Path) -> None:
    r = check_tokenizer_runtime(_write(tmp_path / "b", 16), eval_max_length=32)
    assert r.status == "fail"


def test_truncation_exceeds_positions(tmp_path: Path) -> None:
    assert check_tokenizer_runtime(_write(tmp_path / "c", 128, mpe=64)).status == "fail"


def test_no_truncation_warns(tmp_path: Path) -> None:
    r = check_tokenizer_runtime(_write(tmp_path / "d", None))
    assert r.status == "warn"
    assert r.metrics["encoded_length_of_probe"] == 8192


def test_broken_tokenizer_json_fails(tmp_path: Path) -> None:
    d = tmp_path / "e"
    d.mkdir()
    (d / "tokenizer.json").write_text('{"model": {"type": "Nope"}}')
    assert check_tokenizer_runtime(d).status == "fail"


def test_cli_runtime_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _write(tmp_path / "f", 32)
    (d / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 32}))
    assert main(["check-tokenizer", str(d), "--eval-max-length", "32", "--runtime"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["check"] for r in out] == ["check-tokenizer", "check-tokenizer-runtime"]
