"""Live checks against public Hugging Face repositories at pinned revisions.

Skipped unless ``TMD_HUB_TESTS=1``. CI runs them in a separate job. Weights are downloaded only for models with at
most 17.4M parameters (``verify-onnx``, buffers, revision drift); ``inspect --remote`` downloads metadata only.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from thaki_model_doctor import check_buffers_module, check_revision
from thaki_model_doctor.remote_checks import inspect_remote

pytestmark = pytest.mark.skipif(os.environ.get("TMD_HUB_TESTS") != "1", reason="set TMD_HUB_TESTS=1 (network)")

HUB = Path(__file__).parent / "fixtures" / "hub"
CE = "cross-encoder/ms-marco-TinyBERT-L2-v2"
CE_REV = "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
# An earlier commit of the same repository whose config.json was later reverted ("Revert inadvertent config, tokenizer
# updates"); the weights are byte-identical, only config.json differs.
CE_OLD_REV = "15192f12d2403ed1fd7c16a8841379096c5d4a9b"

# (repo, revision, kwargs, expected statuses of [inspect-remote, check-pooling?, check-tokenizer])
REMOTE_CASES = [
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
     {"expected_pooling": "mean", "expected_normalize": True, "eval_max_length": 256}, ["pass", "pass", "fail"]),
    ("sentence-transformers/paraphrase-MiniLM-L3-v2", "4ca70771034acceecb2e72475f72050fcdde4ddc",
     {"eval_max_length": 128}, ["pass", "pass", "fail"]),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
     {"expected_pooling": "cls", "expected_normalize": True, "eval_max_length": 512}, ["pass", "pass", "pass"]),
    ("intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52",
     {"expected_query_prefix": "query: "}, ["pass", "warn", "pass"]),
    (CE, CE_REV, {"eval_max_length": 512}, ["pass", "pass"]),
    ("prajjwal1/bert-tiny", "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837", {}, ["warn", "warn"]),
]


@pytest.mark.parametrize(("repo", "rev", "kw", "want"), REMOTE_CASES, ids=[c[0] for c in REMOTE_CASES])
def test_inspect_remote_pinned(repo: str, rev: str, kw: dict, want: list[str], tmp_path: Path) -> None:
    res = inspect_remote(repo, rev, save_dir=tmp_path / "saved", **kw)
    assert [r.status for r in res] == want, [(r.check, r.evidence) for r in res]
    assert res[0].metrics["resolved_sha"] == rev
    frozen = HUB / repo.replace("/", "__", 1)
    for f in frozen.rglob("*"):
        if f.is_file() and f.name != "README.md":
            assert (tmp_path / "saved" / f.relative_to(frozen)).read_bytes() == f.read_bytes(), f


def _download(repo: str, rev: str, patterns: list[str], dest: Path) -> Path:
    hub = pytest.importorskip("huggingface_hub")
    return Path(hub.snapshot_download(repo, revision=rev, allow_patterns=patterns, local_dir=str(dest)))


def test_revision_drift_real(tmp_path: Path) -> None:
    files = ["config.json", "model.safetensors"]
    old = _download(CE, CE_OLD_REV, files, tmp_path / "old")
    new = _download(CE, CE_REV, files, tmp_path / "new")
    r = check_revision(old, CE_REV, online_repo=CE)
    assert r.status == "fail"
    assert r.metrics["local_revision"] == CE_OLD_REV
    assert [m["file"] for m in r.metrics["hash_mismatch"]] == ["config.json"]
    r = check_revision(new, CE_REV, online_repo=CE)
    assert r.status == "pass", r.evidence
    assert r.metrics["files_checked"] == 2


def test_rotary_buffers_real_llama(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    d = _download("hf-internal-testing/tiny-random-LlamaForCausalLM", "9fb191250dd56d0ba7ec9785a025ed29c03d5998",
                  ["config.json", "model.safetensors"], tmp_path / "llama")
    model = transformers.AutoModelForCausalLM.from_pretrained(str(d), use_safetensors=True)
    r = check_buffers_module(model)
    assert r.status == "pass", r.evidence
    assert r.metrics["buffers_checked"] >= 1
    with torch.no_grad():  # what a loader that skips non-persistent buffer init leaves behind
        for name, buf in model.named_buffers():
            if name.endswith("inv_freq"):
                buf.copy_(torch.randn_like(buf) * 1e30)
    r = check_buffers_module(model)
    assert r.status == "fail"
    assert any("inv_freq" in e for e in r.evidence)


@pytest.mark.parametrize(("repo", "rev", "mode"), [
    (CE, CE_REV, "reranker"),
    ("sentence-transformers/paraphrase-MiniLM-L3-v2", "4ca70771034acceecb2e72475f72050fcdde4ddc", "embedder"),
])
def test_verify_onnx_real(repo: str, rev: str, mode: str, tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("transformers")
    from thaki_model_doctor.bench import verify_onnx

    patterns = ["*.json", "vocab.txt", "model.safetensors"]
    d = _download(repo, rev, patterns, tmp_path / "m")
    parity, bench = verify_onnx(d, mode=mode, runs=5, warmup=1, threads=1, max_params=22_000_000)
    assert parity.status == "pass", parity.evidence
    assert bench.status == "pass"
