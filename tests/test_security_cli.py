"""Untrusted-input handling and the command line."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import write_json, write_safetensors
from thaki_model_doctor import check_lora, check_pooling, check_revision, inspect_model
from thaki_model_doctor.cli import main
from thaki_model_doctor.io import DoctorInputError, read_safetensors_header, safe_member


@pytest.mark.parametrize("name", ["../x", "a/../../x", "/etc/passwd", "C:\\x", "a\\b", "", "a\x00b"])
def test_safe_member_rejects(tmp_path: Path, name: str) -> None:
    with pytest.raises(DoctorInputError):
        safe_member(tmp_path, name)


def test_safe_member_accepts(tmp_path: Path) -> None:
    assert safe_member(tmp_path, "1_Pooling/config.json") == tmp_path / "1_Pooling" / "config.json"


def test_header_size_cap(tmp_path: Path) -> None:
    p = tmp_path / "huge.safetensors"
    p.write_bytes(struct.pack("<Q", 2 ** 40) + b"{}")
    with pytest.raises(DoctorInputError, match="exceeds"):
        read_safetensors_header(p)


def test_header_not_json(tmp_path: Path) -> None:
    p = write_safetensors(tmp_path / "x.safetensors", {}, header_override=b"\xff\xfe garbage")
    with pytest.raises(DoctorInputError):
        read_safetensors_header(p)


def test_unknown_dtype(tmp_path: Path) -> None:
    hdr = json.dumps({"w": {"dtype": "OBJ", "shape": [1], "data_offsets": [0, 1]}}).encode()
    p = write_safetensors(tmp_path / "x.safetensors", {}, header_override=hdr)
    with pytest.raises(DoctorInputError, match="dtype"):
        read_safetensors_header(p)


def test_index_traversal_is_refused(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_json(d / "model.safetensors.index.json", {"weight_map": {"w": "../../outside.safetensors"}})
    r = inspect_model(d)
    assert r.status == "fail"
    assert any("escapes" in e for e in r.evidence)


def test_modules_json_traversal_is_refused(encoder_dir: Path) -> None:
    write_json(encoder_dir / "modules.json", [{"path": "../../etc", "type": "sentence_transformers.models.Pooling"}])
    assert check_pooling(encoder_dir, "cls").status == "fail"


def test_manifest_traversal_is_refused(encoder_dir: Path, tmp_path: Path) -> None:
    man = write_json(tmp_path / "man.json", {"revision": "a" * 40, "files": {"../secret": "0" * 64}})
    assert check_revision(encoder_dir, manifest=man).status == "fail"


def test_lora_missing_inputs_fail_cleanly(tmp_path: Path) -> None:
    assert check_lora(tmp_path / "nope", tmp_path / "nope2").status == "fail"


def test_no_network_by_default(monkeypatch: pytest.MonkeyPatch, encoder_dir: Path) -> None:
    import socket

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("network used without --online")

    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    assert main(["check-revision", str(encoder_dir), "--expected-revision", "a" * 40]) == 0  # warn, no network


# ------------------------------------------------------------------ CLI


def test_cli_exit_codes(encoder_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-pooling", str(encoder_dir), "--expected", "cls", "--expected-normalize", "true"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "pass" and out["kind"] == "static" and out["check"] == "check-pooling"
    (encoder_dir / "modules.json").unlink()
    assert main(["check-pooling", str(encoder_dir), "--expected", "cls"]) == 1
    assert main(["check-pooling", str(encoder_dir)]) == 0  # warn only
    assert main(["--strict", "check-pooling", str(encoder_dir)]) == 1


def test_cli_buffers_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-buffers"]) == 2


def test_cli_buffers_static_hint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = tmp_path / "rope"
    write_safetensors(d / "model.safetensors", {"q.weight": ("F32", [4, 4])})
    write_json(d / "config.json", {"rope_theta": 10000, "auto_map": {"AutoModel": "modeling.Model"}})
    assert main(["check-buffers", "--model-dir", str(d)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "static" and out["status"] == "warn"


def test_cli_entrypoint_subprocess(encoder_dir: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    proc = subprocess.run([sys.executable, "-m", "thaki_model_doctor.cli", "inspect", str(encoder_dir)],
                          capture_output=True, text=True, env={"PYTHONPATH": str(src)}, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["metrics"]["params"] > 0


def test_cli_quant_skipped_without_numpy_for_npy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    import builtins

    real_import = builtins.__import__

    def fake(name: str, *a: object, **k: object) -> object:
        if name == "numpy":
            raise ImportError("No module named 'numpy'")
        return real_import(name, *a, **k)

    (tmp_path / "a.npy").write_bytes(b"x")
    (tmp_path / "b.npy").write_bytes(b"x")
    monkeypatch.setattr(builtins, "__import__", fake)
    assert main(["check-onnx-parity", str(tmp_path / "a.npy"), str(tmp_path / "b.npy")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "skipped"
