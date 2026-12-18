"""verify-onnx: guards (no dependencies needed) and a live PyTorch -> ONNX Runtime round trip on a randomly
initialised tiny BERT built in the test (no download)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import write_json, write_safetensors
from thaki_model_doctor.bench import verify_onnx
from thaki_model_doctor.cli import main

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "what", "is", "the", "capital", "of", "france", "paris",
         "a", "short", "query", "long", "input", "model", "onnx", "parity", "query", "document"]


def test_refuses_pickle_only(tmp_path: Path) -> None:
    (tmp_path / "pytorch_model.bin").write_bytes(b"not loaded")
    write_json(tmp_path / "config.json", {"model_type": "bert"})
    r = verify_onnx(tmp_path)
    assert r[0].status == "fail" and "pickle" in r[0].evidence[0]


def test_refuses_oversized_before_loading(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "model.safetensors", {"w": ("F32", [1000, 1000])})
    write_json(tmp_path / "config.json", {"model_type": "bert"})
    r = verify_onnx(tmp_path, max_params=999_999)
    assert r[0].status == "fail" and "refusing to load 1,000,000" in r[0].evidence[0]


def test_skips_remote_code(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "model.safetensors", {"w": ("F32", [2, 2])})
    write_json(tmp_path / "config.json", {"auto_map": {"AutoModel": "modeling.M"}})
    assert verify_onnx(tmp_path)[0].status == "skipped"


def _tiny(path: Path, seed: int, reranker: bool = False) -> Path:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch.manual_seed(seed)
    cfg = transformers.BertConfig(vocab_size=len(WORDS), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=32, max_position_embeddings=64, num_labels=1)
    cls = transformers.BertForSequenceClassification if reranker else transformers.BertModel
    model = cls(cfg).eval()
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    (path / "vocab.txt").write_text("\n".join(dict.fromkeys(WORDS)) + "\n")
    tok_cls = getattr(transformers, "BertTokenizerFast", None) or transformers.BertTokenizer
    tok_cls(vocab_file=str(path / "vocab.txt"), model_max_length=64).save_pretrained(str(path))
    return path


def test_embedder_parity_and_benchmark(tmp_path: Path) -> None:
    d = _tiny(tmp_path / "emb", seed=0)
    parity, bench = verify_onnx(d, runs=3, warmup=1, threads=1, max_length=32)
    assert parity.status == "pass", parity.evidence
    assert parity.metrics["min_cosine"] > 0.9999
    assert parity.metrics["exporter"] in ("torchscript", "dynamo")
    assert bench.status == "pass"
    for rt in ("torch", "onnxruntime"):
        assert bench.metrics[rt]["runs"] == 3 and bench.metrics[rt]["p50_ms"] > 0
    assert bench.metrics["rss_peak_mb"]["after_onnx"] >= bench.metrics["rss_peak_mb"]["start"]


def test_reranker_parity(tmp_path: Path) -> None:
    d = _tiny(tmp_path / "rr", seed=1, reranker=True)
    parity, _ = verify_onnx(d, mode="reranker", runs=2, warmup=0, max_length=32)
    assert parity.status == "pass", parity.evidence
    assert parity.metrics["max_abs_logit_diff"] < 1e-3


def test_wrong_graph_fails_and_gates(tmp_path: Path) -> None:
    a = _tiny(tmp_path / "a", seed=0)
    graph = tmp_path / "a.onnx"
    verify_onnx(a, runs=1, warmup=0, save_onnx=graph, max_length=32)
    assert graph.is_file()
    b = _tiny(tmp_path / "b", seed=7)  # same architecture, different weights: the graph no longer matches
    parity, bench = verify_onnx(b, onnx_path=graph, runs=1, warmup=0, max_length=32, max_p95_ms=0.0)
    assert parity.status == "fail" and parity.metrics["exporter"] == "provided"
    assert bench.status == "fail"  # p95 gate of 0 ms


def test_cli_verify_onnx(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _tiny(tmp_path / "cli", seed=0)
    inputs = tmp_path / "texts.txt"
    inputs.write_text("what is the capital of france\nparis\n")
    code = main(["verify-onnx", str(d), "--inputs", str(inputs), "--runs", "2", "--warmup", "0",
                 "-o", str(tmp_path / "r.html")])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["check"] for r in out] == ["verify-onnx", "benchmark"]
    assert out[0]["metrics"]["batch"] == 2
    assert "benchmark" in (tmp_path / "r.html").read_text()
