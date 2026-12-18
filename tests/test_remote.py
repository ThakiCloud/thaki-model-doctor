"""``inspect --remote`` and ``check-revision --online`` without a network: the HTTP layer is replaced by a fake Hub
that serves the frozen fixtures and records every URL requested."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from thaki_model_doctor import check_revision, online
from thaki_model_doctor.cli import main
from thaki_model_doctor.remote_checks import inspect_remote

HUB = Path(__file__).parent / "fixtures" / "hub"
SHA = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class FakeHub:
    def __init__(self, files: dict[str, bytes], extra: list[dict] | None = None, status: int = 200,
                 safetensors: dict | None = None) -> None:
        self.files, self.extra, self.status, self.safetensors = files, extra or [], status, safetensors
        self.urls: list[str] = []

    def siblings(self) -> list[dict]:
        out = []
        for name, data in self.files.items():
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            out.append({"rfilename": name, "size": len(data), "blobId": blob})
        return out + self.extra

    def __call__(self, url: str, max_bytes: int, timeout: float) -> bytes:
        self.urls.append(url)
        if self.status != 200:
            raise online.HubError(f"HTTP {self.status} for {url}")
        if "/api/models/" in url:
            return json.dumps({"sha": SHA, "siblings": self.siblings(), "safetensors": self.safetensors,
                               "gated": False}).encode()
        name = url.split(f"/resolve/{SHA}/", 1)[1]
        if len(self.files[name]) > max_bytes:
            raise online.HubError("too big")
        return self.files[name]


def _files(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in d.rglob("*") if p.is_file()}


WEIGHTS = [{"rfilename": "model.safetensors", "size": 90868376, "lfs": {"sha256": "a" * 64}},
           {"rfilename": "pytorch_model.bin", "size": 90888945, "lfs": {"sha256": "b" * 64}},
           {"rfilename": "onnx/model.onnx", "size": 90405214, "lfs": {"sha256": "c" * 64}}]


def test_remote_never_requests_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(_files(HUB / "sentence-transformers__all-MiniLM-L6-v2"), WEIGHTS,
                  safetensors={"total": 22713728, "parameters": {"F32": 22713216, "I64": 512}})
    monkeypatch.setattr(online, "_get", hub)
    res = inspect_remote("sentence-transformers/all-MiniLM-L6-v2", eval_max_length=256)
    assert [r.check for r in res] == ["inspect-remote", "check-pooling", "check-tokenizer"]
    assert res[0].metrics["params"] == 22713728
    assert res[0].metrics["resolved_sha"] == SHA
    assert res[2].status == "fail"  # 512 / 256 / 128
    assert all(r.target == "hf://sentence-transformers/all-MiniLM-L6-v2@main" for r in res)
    downloads = [u for u in hub.urls if "/resolve/" in u]
    assert downloads and all(u.endswith(".json") for u in downloads)
    assert all(f"/resolve/{SHA}/" in u for u in downloads)  # pinned to the resolved commit
    assert "1_Pooling/config.json" in res[0].metrics["downloaded"]


def test_remote_pickle_only_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(_files(HUB / "prajjwal1__bert-tiny"), [{"rfilename": "pytorch_model.bin", "size": 17756393}])
    monkeypatch.setattr(online, "_get", hub)
    res = inspect_remote("prajjwal1/bert-tiny")
    assert res[0].status == "warn"
    assert any("pickle" in e for e in res[0].evidence)
    assert [r.check for r in res] == ["inspect-remote", "check-tokenizer"]


def test_remote_skips_traversal_and_oversized(monkeypatch: pytest.MonkeyPatch) -> None:
    files = {"config.json": b"{}", "modules.json": json.dumps([{"path": "../../etc", "type": "x.Pooling"}]).encode(),
             "tokenizer.json": b"{" + b" " * 64 + b"}"}
    hub = FakeHub(files, [{"rfilename": "../../etc/config.json", "size": 10}])
    monkeypatch.setattr(online, "_get", hub)
    import tempfile

    from thaki_model_doctor.online import fetch_repo_configs

    with tempfile.TemporaryDirectory() as t:
        got = fetch_repo_configs("a/b", "main", Path(t), max_file_bytes=32)
        assert "tokenizer.json" in got["skipped"]
        assert not any(".." in u for u in hub.urls)


def test_remote_gated_is_a_clean_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(online, "_get", FakeHub({}, status=401))
    res = inspect_remote("org/gated")
    assert len(res) == 1 and res[0].status == "fail"


@pytest.mark.parametrize("repo", ["../x", "a", "a/b/c", "a/b?x=1"])
def test_remote_rejects_bad_repo_ids(repo: str) -> None:
    res = inspect_remote(repo)
    assert res[0].status == "fail"


def test_cli_inspect_remote(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                            capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(online, "_get", FakeHub(_files(HUB / "BAAI__bge-small-en-v1.5"), WEIGHTS[:1]))
    code = main(["inspect", "--remote", "BAAI/bge-small-en-v1.5", "--expected-pooling", "cls",
                 "--save-dir", str(tmp_path / "saved")])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in out] == ["pass", "pass", "pass"]
    assert (tmp_path / "saved" / "modules.json").is_file()
    assert main(["inspect"]) == 2


def test_revision_online_checks_git_blobs_of_local_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_bytes(b'{"a": 1}')
    hub = FakeHub({"config.json": b'{"a": 1}', "README.md": b"x"}, WEIGHTS)
    monkeypatch.setattr(online, "_get", hub)
    r = check_revision(d, SHA, online_repo="org/m")
    assert r.metrics["files_checked"] == 1 and not r.metrics["missing"]  # README/weights not downloaded: fine
    (d / "config.json").write_bytes(b'{"a": 2}')
    r = check_revision(d, SHA, online_repo="org/m")
    assert r.status == "fail" and r.metrics["hash_mismatch"][0]["file"] == "config.json"
