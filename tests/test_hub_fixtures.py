"""Checks on real, unmodified metadata from public Hugging Face repositories (frozen in tests/fixtures/hub).

These pin what the checks report on real configurations, including two real truncation mismatches.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from thaki_model_doctor import check_pooling, check_tokenizer, check_tokenizer_runtime

HUB = Path(__file__).parent / "fixtures" / "hub"
MINILM = HUB / "sentence-transformers__all-MiniLM-L6-v2"
PARAPHRASE = HUB / "sentence-transformers__paraphrase-MiniLM-L3-v2"
BGE = HUB / "BAAI__bge-small-en-v1.5"
E5 = HUB / "intfloat__e5-small-v2"
TINYBERT_CE = HUB / "cross-encoder__ms-marco-TinyBERT-L2-v2"
BERT_TINY = HUB / "prajjwal1__bert-tiny"


def test_minilm_pooling_contract_matches() -> None:
    r = check_pooling(MINILM, "mean", True)
    assert r.status == "pass", r.evidence
    det = r.metrics["detected"]
    assert {k: det[k] for k in ("pooling", "normalize", "prompts", "source")} == {
        "pooling": "mean", "normalize": True, "prompts": {}, "source": "modules.json"}
    assert det["modules"] == ["Transformer", "Pooling", "Normalize"] and det["dimension"] == 384


def test_minilm_three_different_truncation_lengths() -> None:
    # sentence-transformers truncates at 256 (sentence_bert_config.json, the documented contract), the HF tokenizer
    # config says 512, and tokenizer.json itself truncates at 128.
    r = check_tokenizer(MINILM, eval_max_length=256)
    assert r.status == "fail"
    assert r.metrics["declared"] == {
        "tokenizer_config.model_max_length": 512,
        "sentence_bert_config.max_seq_length": 256,
        "config.max_position_embeddings": 512,
        "tokenizer.json.truncation.max_length": 128,
    }
    assert any("tokenizer.json.truncation.max_length = 128" in e for e in r.evidence)
    assert any("tokenizer_config.model_max_length = 512" in e for e in r.evidence)


def test_minilm_tokenizer_json_really_truncates_at_128() -> None:
    pytest.importorskip("tokenizers")
    r = check_tokenizer_runtime(MINILM, eval_max_length=256)
    assert r.status == "fail", r.evidence
    assert r.metrics["stored_truncation"] == 128
    assert r.metrics["encoded_length_of_probe"] == 128


def test_paraphrase_minilm_128_vs_512() -> None:
    r = check_tokenizer(PARAPHRASE, eval_max_length=128)
    assert r.status == "fail"
    assert r.metrics["declared"]["sentence_bert_config.max_seq_length"] == 128
    assert r.metrics["declared"]["tokenizer_config.model_max_length"] == 512


def test_bge_cls_contract_and_consistent_lengths() -> None:
    assert check_pooling(BGE, "cls", True).status == "pass"
    assert check_tokenizer(BGE, eval_max_length=512).status == "pass"


def test_bge_without_modules_json_silently_mean_pools(tmp_path: Path) -> None:
    # The defect we shipped once: drop modules.json from a CLS model and sentence-transformers mean-pools it.
    d = tmp_path / "bge"
    shutil.copytree(BGE, d)
    (d / "modules.json").unlink()
    r = check_pooling(d, "cls", True)
    assert r.status == "fail"
    assert r.metrics["detected"]["pooling"] == "mean"
    assert r.metrics["detected"]["normalize"] is False


def test_e5_query_prefix_is_not_declared() -> None:
    # e5 expects "query: " / "passage: " prefixes but declares no prompts: every caller has to add them by hand.
    r = check_pooling(E5, "mean", True, "query: ")
    assert r.status == "warn"
    assert any("query: " in e for e in r.evidence)


def test_cross_encoder_lengths_consistent() -> None:
    assert check_tokenizer(TINYBERT_CE, eval_max_length=512).status == "pass"


def test_bert_tiny_has_no_sentence_transformers_or_length_config() -> None:
    r = check_pooling(BERT_TINY, "cls")
    assert r.status == "fail"  # no modules.json: mean pooling would be used
    t = check_tokenizer(BERT_TINY)
    assert t.status == "warn"
    assert t.metrics["declared"]["tokenizer_config.model_max_length"] is None
