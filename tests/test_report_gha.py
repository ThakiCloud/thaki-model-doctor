"""HTML report, output files and the GitHub Actions wrapper."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from thaki_model_doctor import gha
from thaki_model_doctor.cli import main
from thaki_model_doctor.report import render_html, render_markdown
from thaki_model_doctor.result import CheckResult


def _hostile() -> CheckResult:
    r = CheckResult(check="check-pooling", kind="static", target="<img src=x onerror=alert(1)>")
    r.worsen("fail", "pooling '</script><script>alert(1)</script>' & more")
    r.summary = "<b>bold</b>\n::error::injected"
    r.metrics["x"] = "</script>"
    return r


def test_html_is_escaped_and_self_contained() -> None:
    doc = render_html([_hostile()], command="thaki-model-doctor check-pooling x", version="0.1.0")
    assert doc.startswith("<!DOCTYPE html>")
    assert "<img" not in doc and "<b>bold" not in doc
    assert doc.count("<script") == 1  # only the JSON data block
    assert "</script><script>" not in doc
    data = re.search(r'<script type="application/json" id="results">(.*?)</script>', doc, re.S)
    assert data and json.loads(data.group(1))[0]["metrics"]["x"] == "</script>"
    assert not re.search(r"(src|href)=[\"']?(https?:)?//", doc)  # no external resources
    assert "Content-Security-Policy" in doc


def test_markdown_summary_escapes_html() -> None:
    md = render_markdown([_hostile()])
    assert "<b>" not in md and "FAIL" in md


def test_cli_format_html_and_output_files(encoder_dir: Path, tmp_path: Path,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    out_json, out_html = tmp_path / "r.json", tmp_path / "sub" / "r.html"
    code = main(["check-tokenizer", str(encoder_dir), "--eval-max-length", "256", "--format", "html",
                 "-o", str(out_json), "-o", str(out_html)])
    assert code == 0
    assert capsys.readouterr().out.startswith("<!DOCTYPE html>")
    assert json.loads(out_json.read_text())["status"] == "pass"
    assert "check-tokenizer" in out_html.read_text()


def test_cli_options_before_subcommand(encoder_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (encoder_dir / "modules.json").unlink()
    assert main(["--strict", "--format", "json", "check-pooling", str(encoder_dir)]) == 1
    assert main(["check-pooling", str(encoder_dir), "--strict"]) == 1


def _run_gha(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, strict: str = "false") -> dict:
    outputs, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    monkeypatch.setenv("TMD_COMMAND", command)
    monkeypatch.setenv("TMD_STRICT", strict)
    monkeypatch.setenv("TMD_REPORT_DIR", str(tmp_path / "report"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert gha.main() == 0  # never fails itself; the action's last step re-raises exit-code
    kv = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    kv["summary"] = summary.read_text()
    return kv


def test_gha_pass_fail_and_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encoder_dir: Path,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    kv = _run_gha(monkeypatch, tmp_path, f"check-pooling '{encoder_dir}' --expected cls")
    assert kv["status"] == "pass" and kv["exit-code"] == "0"
    assert Path(kv["json"]).is_file() and Path(kv["html"]).read_text().startswith("<!DOCTYPE html>")
    (encoder_dir / "modules.json").unlink()
    kv = _run_gha(monkeypatch, tmp_path, f"thaki-model-doctor check-pooling {encoder_dir} --expected cls")
    assert kv["status"] == "fail" and kv["exit-code"] == "1"
    assert "FAIL" in kv["summary"]
    assert "::error title=thaki-model-doctor check-pooling::" in capsys.readouterr().out
    kv = _run_gha(monkeypatch, tmp_path, f"check-pooling {encoder_dir}", strict="true")
    assert kv["exit-code"] == "1"  # warn + strict
    assert _run_gha(monkeypatch, tmp_path, "check-buffers")["exit-code"] == "2"
    assert _run_gha(monkeypatch, tmp_path, "no-such-command")["exit-code"] == "2"
    assert _run_gha(monkeypatch, tmp_path, "")["exit-code"] == "2"


def test_gha_never_runs_a_shell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encoder_dir: Path) -> None:
    marker = tmp_path / "pwned"
    kv = _run_gha(monkeypatch, tmp_path, f"check-pooling {encoder_dir}; touch {marker}")
    assert not marker.exists()
    assert kv["exit-code"] == "2"


def test_workflow_command_escaping() -> None:
    assert gha._escape("a\n::error::b%") == "a%0A::error::b%25"
