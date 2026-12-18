"""Synthetic fixtures: tiny safetensors files and config directories written byte by byte (no real models)."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import pytest

from thaki_model_doctor import online
from thaki_model_doctor.io import DTYPE_BYTES


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test gets empty caches and no network (unless the live Hub tests are enabled)."""
    base = tmp_path_factory.mktemp("caches")
    monkeypatch.setenv("TMD_CACHE_DIR", str(base / "tmd"))
    monkeypatch.setenv("HF_HUB_CACHE", str(base / "hf"))
    for v in ("TMD_OFFLINE", "HF_HUB_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GITHUB_ACTIONS",
              "TMD_USER_AGENT_EXTRA"):
        monkeypatch.delenv(v, raising=False)
    if os.environ.get("TMD_HUB_TESTS") != "1":
        def no_network(req, timeout):  # noqa: ANN001
            raise AssertionError(f"unit tests must not touch the network: {req.full_url}")

        monkeypatch.setattr(online, "_urlopen", no_network)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], metadata: dict | None = None,
                      header_override: bytes | None = None) -> Path:
    header: dict = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        n = math.ceil(math.prod(shape) * DTYPE_BYTES[dtype])
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    if metadata:
        header["__metadata__"] = metadata
    raw = header_override if header_override is not None else json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\x00" * off)
    return path


def write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


ENCODER = {
    "embeddings.word_embeddings.weight": ("F32", [32, 8]),
    "encoder.layer.0.attention.q.weight": ("F32", [8, 8]),
    "encoder.layer.0.attention.v.weight": ("F32", [8, 8]),
    "pooler.dense.weight": ("BF16", [8, 8]),
}


@pytest.fixture
def encoder_dir(tmp_path: Path) -> Path:
    """A healthy CLS + Normalize sentence-transformers encoder with a 256-token contract."""
    d = tmp_path / "encoder"
    write_safetensors(d / "model.safetensors", ENCODER, {"format": "pt"})
    write_json(d / "config.json", {"model_type": "bert", "hidden_size": 8, "max_position_embeddings": 512,
                                   "architectures": ["BertModel"]})
    write_json(d / "tokenizer_config.json", {"model_max_length": 256})
    write_json(d / "sentence_bert_config.json", {"max_seq_length": 256})
    write_json(d / "modules.json", [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
    ])
    write_json(d / "1_Pooling" / "config.json", {"word_embedding_dimension": 8, "pooling_mode_cls_token": True,
                                                 "pooling_mode_mean_tokens": False})
    write_json(d / "config_sentence_transformers.json", {"prompts": {"query": "query: ", "document": ""}})
    return d
