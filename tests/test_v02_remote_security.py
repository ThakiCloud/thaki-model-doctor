"""v0.2 network behaviour without a network (fake Hub with range support), caches, offline mode, secrets, the CLI
and the GitHub Action wrapper."""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import pytest

from conftest import write_json, write_safetensors
from thaki_model_doctor import gha, online
from thaki_model_doctor.cli import main
from thaki_model_doctor.doctor import run_doctor
from thaki_model_doctor.security import redact

SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "org/quant-model"


def _st_bytes(tensors: dict[str, tuple[str, list[int]]]) -> bytes:
    import math

    from thaki_model_doctor.io import DTYPE_BYTES

    header, off = {}, 0
    for name, (dt, shape) in tensors.items():
        n = math.ceil(math.prod(shape) * DTYPE_BYTES[dt])
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * off


class RangeHub:
    """Serves ``files`` at commit SHA: the API listing, whole JSON files, and byte ranges of any file."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.api: list[str] = []
        self.whole: list[str] = []
        self.ranges: list[tuple[str, int, int]] = []

    def listing(self) -> list[dict]:
        out = []
        for name, data in self.files.items():
            if name.endswith((".safetensors", ".gguf")):
                out.append({"rfilename": name, "size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}})
            else:
                out.append({"rfilename": name, "size": len(data),
                            "blobId": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()})
        return out

    def get(self, url: str, max_bytes: int, timeout: float) -> bytes:
        online._request(url)  # the real request builder: offline mode, headers
        if "/api/models/" in url:
            self.api.append(url)
            return json.dumps({"sha": SHA, "siblings": self.listing(), "gated": False}).encode()
        name = url.split(f"/resolve/{SHA}/", 1)[1]
        assert not name.endswith((".safetensors", ".gguf", ".bin")), f"weight file requested whole: {name}"
        self.whole.append(name)
        return self.files[name]

    def get_range(self, url: str, start: int, length: int, timeout: float) -> bytes:
        online._request(url)
        name = url.split(f"/resolve/{SHA}/", 1)[1]
        self.ranges.append((name, start, length))
        return self.files[name][start:start + length]


def _quant_repo() -> dict[str, bytes]:
    cfg = {"architectures": ["LlamaForCausalLM"], "max_position_embeddings": 4096, "torch_dtype": "float16",
           "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64}}
    st = _st_bytes({"l.qweight": ("I32", [32, 64]), "l.scales": ("F16", [2, 64]), "l.qzeros": ("I32", [2, 8]),
                    "embed.weight": ("F16", [64, 256])})
    return {"config.json": json.dumps(cfg).encode(), "generation_config.json": b'{"eos_token_id": 2}',
            "tokenizer_config.json": b'{"model_max_length": 4096}', "tokenizer.json": b'{"model": {"vocab": {}}}',
            "model.safetensors": st}


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> RangeHub:
    h = RangeHub(_quant_repo())
    monkeypatch.setattr(online, "_get", h.get)
    monkeypatch.setattr(online, "_get_range", h.get_range)
    return h


def test_remote_doctor_reads_headers_by_range_only(hub: RangeHub) -> None:
    res = run_doctor(REPO, revision=SHA)
    by = {r.check: r for r in res}
    assert set(by) == {"inspect-remote", "check-tokenizer", "check-quant-config", "check-serving", "check-revision"}
    q = by["check-quant-config"]
    assert q.status == "fail" and any("implies group_size 128" in e for e in q.evidence)  # 256 inputs / 2 groups
    assert by["check-revision"].status == "pass"
    assert by["check-revision"].metrics["metadata_files_verified"] == 4
    st_ranges = [r for r in hub.ranges if r[0] == "model.safetensors"]
    assert st_ranges[0][1:] == (0, 8) and len(st_ranges) == 2
    assert sum(r[2] for r in st_ranges) < len(hub.files["model.safetensors"]) - 1000  # tensor data never read
    assert all(r.target == f"hf://{REPO}@{SHA}" for r in res)


def test_cache_reuse_and_offline(hub: RangeHub, monkeypatch: pytest.MonkeyPatch) -> None:
    run_doctor(REPO, revision=SHA)
    n_api, n_whole, n_range = len(hub.api), len(hub.whole), len(hub.ranges)
    assert n_api == 1 and n_whole == 4 and n_range == 2
    res = run_doctor(REPO, revision=SHA)  # pinned commit: everything from the cache
    assert (len(hub.api), len(hub.whole), len(hub.ranges)) == (n_api, n_whole, n_range)
    assert res[0].metrics["info_from_cache"] is True and len(res[0].metrics["served_from_cache"]) == 4
    monkeypatch.setenv("TMD_OFFLINE", "1")
    res = run_doctor(REPO, revision=SHA)
    assert res[0].status != "fail"
    res = run_doctor(REPO, revision="main")  # never resolved online: no cached ref
    assert res[0].status == "fail" and "network disabled" in res[0].evidence[0]


def test_offline_resolves_branch_from_cached_ref(hub: RangeHub, monkeypatch: pytest.MonkeyPatch) -> None:
    run_doctor(REPO, revision="main")
    monkeypatch.setenv("TMD_OFFLINE", "1")
    res = run_doctor(REPO, revision="main")
    assert res[0].metrics["resolved_sha"] == SHA


def test_hf_cache_is_reused(hub: RangeHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snap = tmp_path / "hf" / "models--org--quant-model" / "snapshots" / SHA
    snap.mkdir(parents=True)
    (snap / "config.json").write_bytes(hub.files["config.json"])
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    run_doctor(REPO, revision=SHA)
    assert "config.json" not in hub.whole


def test_cli_no_network_flag(hub: RangeHub, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", REPO, "--revision", SHA, "--no-network"]) == 1
    assert "network disabled" in capsys.readouterr().out
    assert hub.api == []
    import os

    assert "TMD_OFFLINE" not in os.environ  # restored after the command


def test_remote_gguf_metadata_by_range(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_v02_checks import _gguf_bytes

    g = _gguf_bytes({"general.architecture": (8, "llama"), "general.file_type": (4, 7),
                     "llama.context_length": (4, 2048)}) + b"\0" * 200000
    h = RangeHub({"m.Q4_K_M.gguf": g})
    monkeypatch.setattr(online, "_get", h.get)
    monkeypatch.setattr(online, "_get_range", h.get_range)
    res = run_doctor("org/gguf", revision=SHA, checks=["quant"])
    assert res[0].status == "fail" and any("Q4_K_M but general.file_type is Q8_0" in e for e in res[0].evidence)
    assert sum(r[2] for r in h.ranges) <= 64 * 1024


# ------------------------------------------------------------------------------------------------ secrets


def test_token_is_never_sent_to_redirect_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 34)
    req = online._request("https://huggingface.co/org/m/resolve/abc/config.json")
    assert "Authorization" not in req.headers  # copied on redirect
    assert req.unredirected_hdrs["Authorization"].startswith("Bearer hf_")  # not copied on redirect
    redirected = urllib.request.HTTPRedirectHandler().redirect_request(
        req, None, 302, "Found", {}, "https://cdn-lfs.example.org/blob")
    assert redirected is not None and "Authorization" not in redirected.headers
    assert "Authorization" not in redirected.unredirected_hdrs
    other = online._request("https://evil.example.org/x")
    assert "Authorization" not in other.unredirected_hdrs


def test_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    from thaki_model_doctor import __version__

    assert online.user_agent().startswith(f"thaki-model-doctor/{__version__} ")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("TMD_USER_AGENT_EXTRA", "internal-ci; rm -rf /")
    ua = online.user_agent()
    assert "ci/github-actions" in ua and ua.endswith("internal-cirm-rf/")


def test_redact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_SECRET_TOKEN", "s3cr3t-value-123")
    fake = "abcdefghijklmnopqrstuvwxyz0123"  # token-shaped strings are assembled so secret scanners stay quiet
    text = f"a hf_{fake} b ghp_{fake} c s3cr3t-value-123 Bearer {fake}"
    out = redact(text)
    assert "hf_abc" not in out and "ghp_" not in out and "s3cr3t" not in out and "Bearer abc" not in out


def test_token_never_in_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                capsys: pytest.CaptureFixture[str]) -> None:
    token = "hf_" + "T" * 34
    monkeypatch.setenv("HF_TOKEN", token)
    d = tmp_path / "m"
    write_json(d / "config.json", {"architectures": ["XForCausalLM"], "note": token, "max_position_embeddings": 8})
    outs = [tmp_path / "r.json", tmp_path / "r.md", tmp_path / "r.html"]
    main(["doctor", str(d), "--checks", "serving", *[x for o in outs for x in ("-o", str(o))]])
    captured = capsys.readouterr()
    assert token not in captured.out + captured.err
    for o in outs:
        assert token not in o.read_text()


def test_trust_remote_code_warns_and_skips_by_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = tmp_path / "m"
    write_json(d / "config.json", {"auto_map": {"AutoModel": "modeling.X"}})
    write_safetensors(d / "model.safetensors", {"w": ("F32", [2, 2])})
    from thaki_model_doctor.bench import verify_onnx

    res = verify_onnx(d)
    assert res[0].status == "skipped" and "--trust-remote-code" in res[0].summary
    main(["doctor", str(d), "--checks", "inspect", "--trust-remote-code"])
    assert "executes Python code from the model repository" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ CLI


def test_fail_on_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = tmp_path / "m"
    write_json(d / "config.json", {"model_type": "llama", "max_position_embeddings": 128})  # 2 warnings
    assert main(["doctor", str(d), "--checks", "serving"]) == 0
    assert main(["doctor", str(d), "--checks", "serving", "--fail-on", "warn"]) == 1
    assert main(["--strict", "doctor", str(d), "--checks", "serving"]) == 1
    capsys.readouterr()
    main(["doctor", str(d), "--checks", "serving", "--format", "markdown", "-o", str(tmp_path / "r.md")])
    out = capsys.readouterr().out
    assert out.startswith("# thaki-model-doctor report: WARN") and "| `check-serving` | **WARN** |" in out
    assert (tmp_path / "r.md").read_text().startswith("# thaki-model-doctor report")
    assert main(["doctor", str(d), "--checks", "nope"]) == 2


def test_cli_new_commands(tmp_path: Path) -> None:
    from test_v02_checks import _gptq, _pipe

    q = _gptq(tmp_path / "q", cfg_group=64)
    assert main(["check-quant", str(q)]) == 1
    assert main(["check-serving", str(q), "--max-model-len", "4096"]) == 0
    assert main(["check-serving", str(q), "--max-model-len", "4097"]) == 1
    assert main(["check-diffusers", str(_pipe(tmp_path / "p"))]) == 0
    assert main(["check-quant", "a", "b", "c"]) == 2


# ------------------------------------------------------------------------------------------------ GitHub Action


def test_gha_model_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from test_v02_checks import _gptq

    q = _gptq(tmp_path / "q")
    out, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    for k, v in {"TMD_MODEL": str(q), "TMD_CHECKS": "quant,serving", "TMD_MAX_MODEL_LEN": "8192",
                 "TMD_FAIL_ON": "fail", "TMD_FORMAT": "json", "TMD_REPORT_DIR": str(tmp_path / "rep"),
                 "GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary), "TMD_ARGS": ""}.items():
        monkeypatch.setenv(k, v)
    assert gha.build_argv()[:4] == ["doctor", str(q), "--checks", "quant,serving"]
    assert gha.main() == 0
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs["status"] == "fail" and outputs["exit-code"] == "1"
    assert outputs["report"].endswith("report.json")
    for k in ("json", "markdown", "html"):
        assert Path(outputs[k]).stat().st_size > 0
    assert "check-serving" in summary.read_text()


def test_gha_fail_on_warn_and_legacy_strict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_json(d / "config.json", {"model_type": "llama", "max_position_embeddings": 128})
    out = tmp_path / "out.txt"
    monkeypatch.setenv("TMD_MODEL", str(d))
    monkeypatch.setenv("TMD_CHECKS", "serving")
    monkeypatch.setenv("TMD_REPORT_DIR", str(tmp_path / "rep"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    for env, want in ((("TMD_FAIL_ON", "fail"), "0"), (("TMD_FAIL_ON", "warn"), "1")):
        monkeypatch.setenv(*env)
        out.write_text("")
        gha.main()
        assert f"exit-code={want}" in out.read_text()
    monkeypatch.setenv("TMD_FAIL_ON", "fail")
    monkeypatch.setenv("TMD_STRICT", "true")
    out.write_text("")
    gha.main()
    assert "exit-code=1" in out.read_text()


def test_gha_bad_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("TMD_REPORT_DIR", str(tmp_path / "rep"))
    monkeypatch.setenv("TMD_MODEL", str(tmp_path))
    monkeypatch.setenv("TMD_FORMAT", "pdf")
    gha.main()
    assert "status=error" in out.read_text() and "exit-code=2" in out.read_text()
