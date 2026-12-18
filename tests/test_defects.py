"""Each of the seven release defects: the healthy fixture passes, the broken fixture fails.

The broken fixtures reproduce the defect deliberately, so a check that silently passed everything would fail here.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from conftest import ENCODER, write_json, write_safetensors
from thaki_model_doctor import (
    check_buffers_file,
    check_buffers_module,
    check_lora,
    check_onnx_parity,
    check_pooling,
    check_quant,
    check_revision,
    check_tokenizer,
    inspect_model,
)
from thaki_model_doctor.static_checks import sha256_file

# ------------------------------------------------------------------ 1. pooling / prefix contract


def test_pooling_pass(encoder_dir: Path) -> None:
    r = check_pooling(encoder_dir, "cls", True, "query: ")
    assert r.status == "pass", r.evidence
    assert r.kind == "static"
    assert r.metrics["detected"]["pooling"] == "cls"


def test_pooling_fail_missing_modules_json(encoder_dir: Path) -> None:
    (encoder_dir / "modules.json").unlink()
    r = check_pooling(encoder_dir, "cls", True)
    assert r.status == "fail"
    assert r.metrics["detected"]["pooling"] == "mean"
    assert any("mean" in e and "cls" in e for e in r.evidence)


def test_pooling_fail_wrong_pooling_config(encoder_dir: Path) -> None:
    write_json(encoder_dir / "1_Pooling" / "config.json", {"pooling_mode_mean_tokens": True})
    assert check_pooling(encoder_dir, "cls").status == "fail"


def test_pooling_warn_missing_prefix(encoder_dir: Path) -> None:
    (encoder_dir / "config_sentence_transformers.json").unlink()
    r = check_pooling(encoder_dir, "cls", True, "query: ")
    assert r.status == "warn"


# ------------------------------------------------------------------ 2. tokenizer truncation length


def test_tokenizer_pass(encoder_dir: Path) -> None:
    r = check_tokenizer(encoder_dir, eval_max_length=256)
    assert r.status == "pass", r.evidence


def test_tokenizer_fail_512_vs_256(encoder_dir: Path) -> None:
    write_json(encoder_dir / "tokenizer_config.json", {"model_max_length": 512})
    r = check_tokenizer(encoder_dir, eval_max_length=256)
    assert r.status == "fail"
    assert any("tokenizer_config.model_max_length = 512" in e for e in r.evidence)


def test_tokenizer_fail_exceeds_positions(encoder_dir: Path) -> None:
    write_json(encoder_dir / "tokenizer_config.json", {"model_max_length": 1024})
    write_json(encoder_dir / "sentence_bert_config.json", {"max_seq_length": 1024})
    assert check_tokenizer(encoder_dir).status == "fail"


def test_tokenizer_padding_offset_is_ok(encoder_dir: Path) -> None:
    write_json(encoder_dir / "config.json", {"max_position_embeddings": 258})
    assert check_tokenizer(encoder_dir, 256).status == "pass"


# ------------------------------------------------------------------ 3. non-persistent buffers

try:
    import numpy as np
except ImportError:  # numpy is optional; only buffer/parity fixtures need it
    np = None
needs_np = pytest.mark.skipif(np is None, reason="numpy not installed")


def _rope(dim: int = 8, base: float = 10000.0, n: int = 16) -> dict:
    inv = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
    t = np.outer(np.arange(n), inv)
    emb = np.concatenate([t, t], axis=-1)
    return {"rotary.inv_freq": inv, "rotary.cos_cached": np.cos(emb), "rotary.sin_cached": np.sin(emb),
            "embeddings.position_ids": np.arange(n).reshape(1, n)}


@needs_np
def test_buffers_file_pass(tmp_path: Path) -> None:
    p = tmp_path / "ok.npz"
    np.savez(p, **_rope())
    r = check_buffers_file(p, rope_base=10000, rope_dim=8)
    assert r.status == "pass", r.evidence
    assert r.kind == "runtime"
    assert r.metrics["buffers_checked"] == 4


@needs_np
def test_buffers_file_fail_garbage(tmp_path: Path) -> None:
    bufs = _rope()
    rng = np.random.default_rng(0)
    bufs["rotary.inv_freq"] = rng.normal(0, 1e30, size=4)  # what uninitialised memory looks like
    bufs["embeddings.position_ids"] = np.zeros((1, 16), dtype=np.int64)
    p = tmp_path / "bad.npz"
    np.savez(p, **bufs)
    r = check_buffers_file(p)
    assert r.status == "fail"
    assert any("position_ids" in e for e in r.evidence)
    assert any("inv_freq" in e for e in r.evidence)


@needs_np
def test_buffers_file_fail_wrong_base(tmp_path: Path) -> None:
    p = tmp_path / "base.npz"
    np.savez(p, **_rope(base=500000.0))
    assert check_buffers_file(p, rope_base=10000, rope_dim=8).status == "fail"


@needs_np
def test_buffers_module_torch() -> None:
    torch = pytest.importorskip("torch")

    class Rotary(torch.nn.Module):
        def __init__(self, dim: int = 8, base: float = 10000.0, garbage: bool = False) -> None:
            super().__init__()
            self.dim, self.base = dim, base
            inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            if garbage:
                inv = torch.full_like(inv, float("nan"))
            self.register_buffer("inv_freq", inv, persistent=False)

    class Model(torch.nn.Module):
        def __init__(self, garbage: bool) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.rotary = Rotary(garbage=garbage)
            pid = torch.arange(16).unsqueeze(0)
            if garbage:
                pid = torch.full_like(pid, 7)
            self.register_buffer("position_ids", pid, persistent=False)

    ok = check_buffers_module(Model(garbage=False))
    assert ok.status == "pass", ok.evidence
    bad = check_buffers_module(Model(garbage=True))
    assert bad.status == "fail"
    assert bad.metrics["buffers_checked"] == 2


# ------------------------------------------------------------------ 4. ONNX <-> PyTorch parity


def _vecs(n: int = 6, d: int = 8, seed: int = 1) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)).tolist()


@needs_np
def test_parity_embedder_pass(tmp_path: Path) -> None:
    a = _vecs()
    b = [[x + 1e-6 for x in row] for row in a]
    write_json(tmp_path / "a.json", a)
    np.save(tmp_path / "b.npy", np.array(b))
    r = check_onnx_parity(tmp_path / "a.json", tmp_path / "b.npy")
    assert r.status == "pass", r.evidence
    assert r.metrics["min_cosine"] > 0.999999


@needs_np
def test_parity_embedder_fail(tmp_path: Path) -> None:
    a = _vecs()
    b = [row[:] for row in a]
    b[3] = _vecs(1, 8, seed=9)[0]  # one row diverges (e.g. a wrong pooling path in one runtime)
    write_json(tmp_path / "a.json", a)
    write_json(tmp_path / "b.json", b)
    r = check_onnx_parity(tmp_path / "a.json", tmp_path / "b.json")
    assert r.status == "fail"
    assert r.metrics["argmin_row"] == 3


def test_parity_reranker(tmp_path: Path) -> None:
    write_json(tmp_path / "t.json", [1.0, -2.0, 3.5])
    write_json(tmp_path / "o.json", [1.00001, -2.00002, 3.5])
    write_json(tmp_path / "bad.json", [1.0, -2.0, 3.6])
    assert check_onnx_parity(tmp_path / "t.json", tmp_path / "o.json", "reranker").status == "pass"
    r = check_onnx_parity(tmp_path / "t.json", tmp_path / "bad.json", "reranker")
    assert r.status == "fail"
    assert math.isclose(r.metrics["max_abs_logit_diff"], 0.1, rel_tol=1e-6)


def test_parity_shape_and_nan_fail(tmp_path: Path) -> None:
    write_json(tmp_path / "a.json", [[1.0, 0.0], [0.0, 1.0]])
    write_json(tmp_path / "short.json", [[1.0, 0.0]])
    (tmp_path / "nan.jsonl").write_text("[1.0, NaN]\n[0.0, 1.0]\n")
    assert check_onnx_parity(tmp_path / "a.json", tmp_path / "short.json").status == "fail"
    assert check_onnx_parity(tmp_path / "a.json", tmp_path / "nan.jsonl").status == "fail"


# ------------------------------------------------------------------ 5. LoRA key naming


def _base(tmp_path: Path) -> Path:
    d = tmp_path / "base"
    write_safetensors(d / "model-00001-of-00002.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 8]),
        "model.layers.0.self_attn.v_proj.weight": ("BF16", [16, 8]),
    })
    write_safetensors(d / "model-00002-of-00002.safetensors", {"lm_head.weight": ("BF16", [32, 8])})
    write_json(d / "model.safetensors.index.json", {"weight_map": {
        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.self_attn.v_proj.weight": "model-00001-of-00002.safetensors",
        "lm_head.weight": "model-00002-of-00002.safetensors"}})
    return d


def _adapter(tmp_path: Path, prefix: str, name: str = "adapter", r: int = 4) -> Path:
    d = tmp_path / name
    t = {}
    for m in ("q_proj", "v_proj"):
        t[f"{prefix}layers.0.self_attn.{m}.lora_A.weight"] = ("F32", [r, 8])
        t[f"{prefix}layers.0.self_attn.{m}.lora_B.weight"] = ("F32", [16, r])
    write_safetensors(d / "adapter_model.safetensors", t)
    write_json(d / "adapter_config.json", {"peft_type": "LORA", "r": r, "target_modules": ["q_proj", "v_proj"]})
    return d


def test_lora_pass(tmp_path: Path) -> None:
    r = check_lora(_adapter(tmp_path, "base_model.model.model."), _base(tmp_path))
    assert r.status == "pass", r.evidence
    assert r.metrics["match_ratio"] == 1.0


def test_lora_fail_prefix_mismatch(tmp_path: Path) -> None:
    # e.g. an adapter trained on a multimodal wrapper ("model.language_model.") applied to the text-only base.
    r = check_lora(_adapter(tmp_path, "base_model.model.model.language_model."), _base(tmp_path))
    assert r.status == "fail"
    assert r.metrics["match_ratio"] == 0.0
    hint = r.metrics["prefix_hint"]
    assert hint["would_match"] == 2
    assert hint["adapter_prefix"] == "model.language_model"
    assert hint["base_prefix"] == "model"


def test_lora_fail_shape(tmp_path: Path) -> None:
    d = tmp_path / "shape"
    write_safetensors(d / "adapter_model.safetensors", {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", [4, 12]),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [16, 4])})
    assert check_lora(d, _base(tmp_path)).status == "fail"


# ------------------------------------------------------------------ 6. revision / sha


def _snapshot(tmp_path: Path, rev: str) -> Path:
    snap = tmp_path / "models--org--m" / "snapshots" / rev
    write_safetensors(snap / "model.safetensors", ENCODER)
    write_json(snap / "config.json", {"model_type": "bert"})
    return snap


def test_revision_pass(tmp_path: Path) -> None:
    rev = "a" * 40
    snap = _snapshot(tmp_path, rev)
    man = write_json(tmp_path / "manifest.json",
                     {"revision": rev, "files": {"model.safetensors": sha256_file(snap / "model.safetensors")}})
    r = check_revision(snap, manifest=man)
    assert r.status == "pass", r.evidence
    assert r.metrics["files_checked"] == 1


def test_revision_fail_other_commit(tmp_path: Path) -> None:
    snap = _snapshot(tmp_path, "b" * 40)
    r = check_revision(snap, expected_revision="a" * 12)
    assert r.status == "fail"


def test_revision_fail_hash(tmp_path: Path) -> None:
    rev = "c" * 40
    snap = _snapshot(tmp_path, rev)
    man = write_json(tmp_path / "m.json", {"revision": rev, "files": {"model.safetensors": "0" * 64,
                                                                      "tokenizer.json": "1" * 64}})
    r = check_revision(snap, manifest=man)
    assert r.status == "fail"
    assert r.metrics["missing"] == ["tokenizer.json"]
    assert len(r.metrics["hash_mismatch"]) == 1


def test_revision_local_dir_metadata(tmp_path: Path) -> None:
    d = tmp_path / "local"
    write_safetensors(d / "model.safetensors", ENCODER)
    meta = d / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "model.safetensors.metadata").write_text("d" * 40 + "\netag\n123\n")
    assert check_revision(d, expected_revision="d" * 40).status == "pass"
    assert check_revision(d, expected_revision="e" * 40).status == "fail"


# ------------------------------------------------------------------ 7. INT8 fidelity


def test_quant_pass(tmp_path: Path) -> None:
    ref = {"q1": [0.9, 0.5, 0.1, -0.3], "q2": [2.0, 1.0, 0.0, 3.0]}
    qnt = {"q1": [0.88, 0.52, 0.12, -0.31], "q2": [1.9, 1.1, 0.05, 2.8]}
    r = check_quant(write_json(tmp_path / "r.json", ref), write_json(tmp_path / "q.json", qnt))
    assert r.status == "pass", r.evidence
    assert math.isclose(r.metrics["min_spearman"], 1.0)
    assert r.metrics["top1_agreement"] == 1.0


def test_quant_fail_rank_collapse(tmp_path: Path) -> None:
    ref = {"q1": [5.0, 4.0, 3.0, 2.0, 1.0], "q2": [1.0, 2.0, 3.0, 4.0, 5.0]}
    qnt = {"q1": [5.0, 4.0, 3.0, 2.0, 1.0], "q2": [3.0, 5.0, 1.0, 4.0, 2.0]}  # one group scrambled
    r = check_quant(write_json(tmp_path / "r.json", ref), write_json(tmp_path / "q.json", qnt))
    assert r.status == "fail"
    assert r.metrics["worst_group"] == "q2"


def test_quant_warn_band(tmp_path: Path) -> None:
    ref = list(range(40))
    qnt = list(range(40))
    qnt[0], qnt[12] = qnt[12], qnt[0]  # one swap: rho = 1 - 6*288/63960 ~= 0.973
    r = check_quant(write_json(tmp_path / "r.json", [float(x) for x in ref]),
                    write_json(tmp_path / "q.json", [float(x) for x in qnt]))
    assert 0.95 <= r.metrics["min_spearman"] < 0.98
    assert r.status == "warn"


def test_spearman_ties() -> None:
    from thaki_model_doctor.numeric import spearman

    assert math.isclose(spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)
    assert math.isclose(spearman([1, 2, 3], [3, 2, 1]), -1.0)


# ------------------------------------------------------------------ inspect


def test_inspect_healthy(encoder_dir: Path) -> None:
    r = inspect_model(encoder_dir)
    assert r.status == "pass", r.evidence
    assert r.metrics["params"] == 32 * 8 + 3 * 64
    assert r.metrics["dtype_params"] == {"F32": 32 * 8 + 128, "BF16": 64}


def test_inspect_missing_shard(tmp_path: Path) -> None:
    d = _base(tmp_path)
    (d / "model-00002-of-00002.safetensors").unlink()
    assert inspect_model(d).status == "fail"


def test_inspect_flags_pickle_without_loading(encoder_dir: Path) -> None:
    (encoder_dir / "pytorch_model.bin").write_bytes(b"\x80\x04not-a-real-pickle")
    r = inspect_model(encoder_dir)
    assert r.status == "warn"
    assert any("NOT loaded" in e for e in r.evidence)


def test_inspect_does_not_copy_bodies(tmp_path: Path, encoder_dir: Path) -> None:
    # A header that claims more data than the file holds must be rejected, not trusted.
    big = tmp_path / "liar.safetensors"
    shutil.copy(encoder_dir / "model.safetensors", big)
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [10 ** 9], "data_offsets": [0, 4 * 10 ** 9]}}).encode()
    write_safetensors(big, {}, header_override=hdr)
    assert inspect_model(big).status == "fail"
