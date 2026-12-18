"""v0.2 checks on synthetic fixtures: each defect is rebuilt byte by byte next to its healthy version."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from conftest import write_json, write_safetensors
from thaki_model_doctor import check_pooling, check_tokenizer
from thaki_model_doctor.diffusers_checks import check_diffusers
from thaki_model_doctor.doctor import check_onnx_static, parse_checks, run_doctor
from thaki_model_doctor.gguf import name_tag
from thaki_model_doctor.io import DoctorInputError
from thaki_model_doctor.quant_checks import check_quant_config
from thaki_model_doctor.serving_checks import check_serving, derived_max_len
from thaki_model_doctor.view import local_view

# ------------------------------------------------------------------------------------------------ pooling


def _modules(d: Path, order: list[tuple[str, str]]) -> None:
    write_json(d / "modules.json", [{"idx": i, "name": str(i), "path": p, "type": f"sentence_transformers.models.{t}"}
                                    for i, (t, p) in enumerate(order)])


def test_pooling_healthy(encoder_dir: Path) -> None:
    r = check_pooling(encoder_dir, "cls", True)
    assert r.status == "pass", r.evidence
    assert r.metrics["detected"]["modules"] == ["Transformer", "Pooling", "Normalize"]


def test_pooling_normalize_before_pooling_fails(encoder_dir: Path) -> None:
    _modules(encoder_dir, [("Transformer", ""), ("Normalize", "2_Normalize"), ("Pooling", "1_Pooling")])
    r = check_pooling(encoder_dir)
    assert r.status == "fail" and any("before Pooling" in e for e in r.evidence)


def test_pooling_dense_after_normalize_warns(encoder_dir: Path) -> None:
    _modules(encoder_dir, [("Transformer", ""), ("Pooling", "1_Pooling"), ("Normalize", "2_Normalize"),
                           ("Dense", "3_Dense")])
    r = check_pooling(encoder_dir)
    assert r.status == "warn" and any("no longer unit-length" in e for e in r.evidence)


def test_pooling_config_missing_or_empty_fails(encoder_dir: Path) -> None:
    (encoder_dir / "1_Pooling" / "config.json").unlink()
    assert check_pooling(encoder_dir).status == "fail"
    write_json(encoder_dir / "1_Pooling" / "config.json", {"word_embedding_dimension": 8})
    r = check_pooling(encoder_dir)
    assert r.status == "fail" and any("no pooling mode" in e for e in r.evidence)


def test_pooling_dimension_mismatch_fails(encoder_dir: Path) -> None:
    write_json(encoder_dir / "1_Pooling" / "config.json", {"word_embedding_dimension": 16,
                                                           "pooling_mode_cls_token": True})
    r = check_pooling(encoder_dir)
    assert r.status == "fail" and any("hidden_size 8" in e for e in r.evidence)


def test_pooling_multi_mode_warns(encoder_dir: Path) -> None:
    write_json(encoder_dir / "1_Pooling" / "config.json", {"word_embedding_dimension": 8,
                                                           "pooling_mode_cls_token": True,
                                                           "pooling_mode_mean_tokens": True})
    r = check_pooling(encoder_dir)
    assert r.status == "warn" and r.metrics["detected"]["pooling"] == "cls+mean"


# ------------------------------------------------------------------------------------------------ tokenizer


def _tokenizer_json(d: Path, vocab: dict[str, int], added: list[int]) -> None:
    write_json(d / "tokenizer.json", {"model": {"type": "WordPiece", "vocab": vocab},
                                      "added_tokens": [{"id": i, "content": f"<t{i}>"} for i in added],
                                      "truncation": None})


def test_tokenizer_ids_beyond_vocab_size_fail(encoder_dir: Path) -> None:
    _tokenizer_json(encoder_dir, {f"w{i}": i for i in range(32)}, [])
    assert check_tokenizer(encoder_dir).status == "pass"  # ids 0..31, vocab_size 32 (config.json has none: skip)
    cfg = json.loads((encoder_dir / "config.json").read_text())
    write_json(encoder_dir / "config.json", {**cfg, "vocab_size": 32})
    assert check_tokenizer(encoder_dir).status == "pass"
    _tokenizer_json(encoder_dir, {f"w{i}": i for i in range(32)}, [32, 33])
    r = check_tokenizer(encoder_dir)
    assert r.status == "fail" and r.metrics["vocab"]["tokenizer_max_id"] == 33


def test_tokenizer_listing_without_vocab_warns(encoder_dir: Path) -> None:
    r = check_tokenizer(encoder_dir, listing=["config.json", "tokenizer_config.json"])
    assert r.status == "warn" and any("vocabulary" in e for e in r.evidence)


# ------------------------------------------------------------------------------------------------ quant

LLAMA_CFG = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 256,
             "max_position_embeddings": 4096, "torch_dtype": "float16", "vocab_size": 64}


def _gptq(d: Path, bits: int = 4, group: int = 128, cfg_bits: int | None = None, cfg_group: int | None = 128,
          scale_rows: int | None = None) -> Path:
    in_f, out_f = 256, 64
    groups = scale_rows if scale_rows is not None else in_f // group
    write_safetensors(d / "model.safetensors", {
        "model.embed_tokens.weight": ("F16", [64, 256]),
        "model.layers.0.mlp.down_proj.qweight": ("I32", [in_f * bits // 32, out_f]),
        "model.layers.0.mlp.down_proj.qzeros": ("I32", [groups, out_f * bits // 32]),
        "model.layers.0.mlp.down_proj.scales": ("F16", [groups, out_f]),
        "model.layers.0.mlp.down_proj.g_idx": ("I32", [in_f]),
    })
    qc: dict = {"quant_method": "gptq", "desc_act": False}
    if cfg_bits is not None or bits:
        qc["bits"] = cfg_bits if cfg_bits is not None else bits
    if cfg_group is not None:
        qc["group_size"] = cfg_group
    write_json(d / "config.json", {**LLAMA_CFG, "quantization_config": qc})
    return d


def test_gptq_healthy(tmp_path: Path) -> None:
    r = check_quant_config(local_view(_gptq(tmp_path / "m")))
    assert r.status == "pass", r.evidence
    assert r.metrics["implied_by_tensors"]["config.json quantization_config"]["group_size"] == 128


def test_gptq_group_size_contradicts_scales(tmp_path: Path) -> None:
    r = check_quant_config(local_view(_gptq(tmp_path / "m", cfg_group=64)))
    assert r.status == "fail" and any("implies group_size 128" in e for e in r.evidence)


def test_gptq_bits_contradict_packing(tmp_path: Path) -> None:
    r = check_quant_config(local_view(_gptq(tmp_path / "m", bits=8, cfg_bits=4)))
    assert r.status == "fail" and any("imply 8-bit" in e for e in r.evidence)


def test_gptq_missing_bits_and_group(tmp_path: Path) -> None:
    d = _gptq(tmp_path / "m")
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "gptq"}
    write_json(d / "config.json", cfg)
    r = check_quant_config(local_view(d))
    assert r.status == "fail" and any("no 'bits'" in e for e in r.evidence)
    assert any("no 'group_size'" in e for e in r.evidence)


def test_quant_config_on_dense_weights_fails(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_safetensors(d / "model.safetensors", {"model.layers.0.mlp.down_proj.weight": ("BF16", [64, 256])})
    write_json(d / "config.json", {**LLAMA_CFG, "quantization_config": {"quant_method": "awq", "bits": 4,
                                                                        "group_size": 128}})
    r = check_quant_config(local_view(d))
    assert r.status == "fail" and any("never quantized" in e or "qweight" in e for e in r.evidence)


def test_quantized_tensors_without_config_fail(tmp_path: Path) -> None:
    d = _gptq(tmp_path / "m")
    write_json(d / "config.json", LLAMA_CFG)
    r = check_quant_config(local_view(d))
    assert r.status == "fail" and any("no quantization_config" in e for e in r.evidence)


def test_dense_model_without_config_passes(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_safetensors(d / "model.safetensors", {"w.weight": ("BF16", [4, 4])})
    write_json(d / "config.json", LLAMA_CFG)
    r = check_quant_config(local_view(d))
    assert r.status == "pass" and "dense" in r.summary


def test_awq_group_mismatch(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_safetensors(d / "model.safetensors", {
        "l.qweight": ("I32", [256, 64 * 4 // 32]), "l.scales": ("F16", [2, 64]), "l.qzeros": ("I32", [2, 8])})
    write_json(d / "config.json", {**LLAMA_CFG, "quantization_config": {"quant_method": "awq", "bits": 4,
                                                                        "group_size": 128, "version": "gemm"}})
    assert check_quant_config(local_view(d)).status == "pass"
    write_json(d / "quant_config.json", {"w_bit": 4, "q_group_size": 64})
    r = check_quant_config(local_view(d))
    assert r.status == "fail" and any("group_size disagrees" in e for e in r.evidence)


def _nvfp4_ct(d: Path, scale_dtype: str = "F8_E4M3", group: int = 16, scale_cols: int | None = None) -> Path:
    in_f, out_f = 256, 64
    write_safetensors(d / "model.safetensors", {
        "l.weight_packed": ("U8", [out_f, in_f // 2]),
        "l.weight_scale": (scale_dtype, [out_f, scale_cols or in_f // 16]),
        "l.weight_global_scale": ("F32", [1]),
        "lm_head.weight": ("BF16", [64, 256]),
    })
    write_json(d / "config.json", {**LLAMA_CFG, "torch_dtype": "bfloat16", "quantization_config": {
        "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
            "num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": group}}}}})
    return d


def test_nvfp4_compressed_tensors(tmp_path: Path) -> None:
    assert check_quant_config(local_view(_nvfp4_ct(tmp_path / "ok"))).status == "pass"
    r = check_quant_config(local_view(_nvfp4_ct(tmp_path / "dt", scale_dtype="F16")))
    assert r.status == "fail" and any("F8_E4M3" in e for e in r.evidence)
    r = check_quant_config(local_view(_nvfp4_ct(tmp_path / "gs", group=32)))
    assert r.status == "fail" and any("NVFP4 is 4-bit float, group 16" in e for e in r.evidence)
    r = check_quant_config(local_view(_nvfp4_ct(tmp_path / "cols", scale_cols=8)))
    assert r.status == "fail" and any("group_size 32" in e for e in r.evidence)


def test_modelopt_nvfp4(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_safetensors(d / "model.safetensors", {"l.weight": ("U8", [64, 128]), "l.weight_scale": ("F8_E4M3", [64, 16]),
                                                "l.weight_scale_2": ("F32", [])})
    write_json(d / "config.json", {**LLAMA_CFG, "quantization_config": {"quant_method": "modelopt",
                                                                        "quant_algo": "NVFP4"}})
    write_json(d / "hf_quant_config.json", {"quantization": {"quant_algo": "NVFP4", "group_size": 16}})
    r = check_quant_config(local_view(d))
    assert r.status == "pass", r.evidence
    write_json(d / "hf_quant_config.json", {"quantization": {"quant_algo": "FP8", "group_size": 16}})
    assert check_quant_config(local_view(d)).status == "fail"  # sources disagree on quant_algo


def test_fp8_block_scale_shape(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_safetensors(d / "model.safetensors", {"l.weight": ("F8_E4M3", [256, 512]),
                                                "l.weight_scale_inv": ("F32", [2, 4])})
    write_json(d / "config.json", {**LLAMA_CFG, "quantization_config": {"quant_method": "fp8",
                                                                        "weight_block_size": [128, 128]}})
    assert check_quant_config(local_view(d)).status == "pass"
    write_safetensors(d / "model.safetensors", {"l.weight": ("F8_E4M3", [256, 512]),
                                                "l.weight_scale_inv": ("F32", [4, 4])})
    assert check_quant_config(local_view(d)).status == "fail"


def test_bnb_and_missing_dtype(tmp_path: Path) -> None:
    d = tmp_path / "m"
    cfg = {k: v for k, v in LLAMA_CFG.items() if k != "torch_dtype"}
    write_json(d / "config.json", {**cfg, "quantization_config": {"quant_method": "bitsandbytes",
                                                                  "load_in_4bit": True, "load_in_8bit": True}})
    r = check_quant_config(local_view(d))
    assert r.status == "fail" and any("both true" in e for e in r.evidence)
    assert any("no torch_dtype" in e for e in r.evidence)


def _gguf_bytes(kv: dict[str, tuple[int, object]]) -> bytes:
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, (typ, val) in kv.items():
        out += s(k) + struct.pack("<I", typ)
        if typ == 8:
            out += s(str(val))
        elif typ == 4:
            out += struct.pack("<I", int(val))  # type: ignore[arg-type]
        elif typ == 9:  # array of strings
            items = list(val)  # type: ignore[call-overload]
            out += struct.pack("<IQ", 8, len(items)) + b"".join(s(i) for i in items)
    return out


def _gguf(path: Path, ftype: int, ctx: int = 2048) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_gguf_bytes({"general.architecture": (8, "llama"), "general.name": (8, "tiny"),
                                  "llama.context_length": (4, ctx),
                                  "tokenizer.ggml.tokens": (9, [f"t{i}" for i in range(500)]),
                                  "general.file_type": (4, ftype)}))
    return path


def test_gguf_name_matches_file_type(tmp_path: Path) -> None:
    _gguf(tmp_path / "g" / "tiny.Q4_K_M.gguf", 15)
    r = check_quant_config(local_view(tmp_path / "g"))
    assert r.status == "pass", r.evidence
    assert r.metrics["gguf"]["tiny.Q4_K_M.gguf"]["file_type"] == "Q4_K_M"
    _gguf(tmp_path / "g" / "tiny.Q8_0.gguf", 15)
    r = check_quant_config(local_view(tmp_path / "g"))
    assert r.status == "fail" and any("file name says Q8_0 but general.file_type is Q4_K_M" in e
                                      for e in r.evidence)


def test_gguf_bad_magic_and_context(tmp_path: Path) -> None:
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "x.Q4_0.gguf").write_bytes(b"NOPE" + b"\0" * 40)
    assert check_quant_config(local_view(tmp_path / "g")).status == "fail"
    _gguf(tmp_path / "h" / "x.Q4_0.gguf", 2, ctx=8192)
    write_json(tmp_path / "h" / "config.json", LLAMA_CFG)
    r = check_quant_config(local_view(tmp_path / "h"))
    assert r.status == "warn" and any("context_length 8192" in e for e in r.evidence)


@pytest.mark.parametrize(("name", "tag"), [("m-Q4_K_M.gguf", "Q4_K_M"), ("m.IQ2_XXS.gguf", "IQ2_XXS"),
                                           ("model-f16.gguf", "F16"), ("model.gguf", None),
                                           ("qwen2-7b-instruct-q5_k_s.gguf", "Q5_K_S")])
def test_gguf_name_tag(name: str, tag: str | None) -> None:
    assert name_tag(name) == tag


# ------------------------------------------------------------------------------------------------ serving


def _llm(d: Path, **over: object) -> Path:
    write_json(d / "config.json", {**LLAMA_CFG, **over})
    write_json(d / "generation_config.json", {"eos_token_id": 2, "bos_token_id": 1})
    write_json(d / "tokenizer_config.json", {"model_max_length": 4096, "chat_template": "{{ x }}"})
    return d


def test_serving_healthy_and_max_len(tmp_path: Path) -> None:
    d = _llm(tmp_path / "m", eos_token_id=2)
    v = local_view(d, with_tensors=False)
    assert check_serving(v, 4096).status == "pass"
    r = check_serving(v, 8192)
    assert r.status == "fail" and any("exceeds the derived limit 4096" in e for e in r.evidence)


def test_serving_rope_scaling_variants(tmp_path: Path) -> None:
    yarn = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 4096}
    assert derived_max_len({"max_position_embeddings": 4096, "rope_scaling": yarn})[0] == 16384
    assert derived_max_len({"max_position_embeddings": 2048, "rope_scaling": {"type": "linear", "factor": 2}})[0] \
        == 4096
    assert derived_max_len({"text_config": {"max_position_embeddings": 1024}})[0] == 1024
    v = local_view(_llm(tmp_path / "a", rope_scaling={"rope_type": "yarn", "type": "linear", "factor": 4.0}),
                   with_tensors=False)
    r = check_serving(v)
    assert r.status == "fail" and any("rope_type='yarn' but rope_scaling.type='linear'" in e for e in r.evidence)
    v = local_view(_llm(tmp_path / "b", rope_scaling={"rope_type": "dynamic"}), with_tensors=False)
    assert check_serving(v).status == "fail"
    v = local_view(_llm(tmp_path / "c", rope_scaling={"rope_type": "llama3", "factor": 8.0}), with_tensors=False)
    r = check_serving(v)
    assert r.status == "fail" and any("low_freq_factor" in e for e in r.evidence)
    v = local_view(_llm(tmp_path / "d", rope_scaling={"rope_type": "yarn", "factor": 4.0}), with_tensors=False)
    assert check_serving(v).status == "warn"


def test_serving_generation_config(tmp_path: Path) -> None:
    d = _llm(tmp_path / "m", eos_token_id=128001)
    r = check_serving(local_view(d, with_tensors=False))
    assert r.status == "warn" and any("shares nothing" in e for e in r.evidence)
    (d / "generation_config.json").unlink()
    r = check_serving(local_view(d, with_tensors=False))
    assert r.status == "warn" and any("no generation_config.json" in e for e in r.evidence)


def test_serving_missing_dtype_and_arch(tmp_path: Path) -> None:
    d = tmp_path / "m"
    write_json(d / "config.json", {"model_type": "llama", "max_position_embeddings": 128})
    r = check_serving(local_view(d, with_tensors=False))
    assert r.status == "warn" and len([e for e in r.evidence if e.startswith("[warn]")]) == 2


# ------------------------------------------------------------------------------------------------ diffusers


def _pipe(d: Path) -> Path:
    write_json(d / "model_index.json", {
        "_class_name": "StableDiffusionPipeline", "_diffusers_version": "0.30.0",
        "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModel"], "tokenizer": ["transformers", "CLIPTokenizer"],
        "scheduler": ["diffusers", "PNDMScheduler"], "safety_checker": [None, None],
        "feature_extractor": [None, None]})
    for comp, wname in (("unet", "diffusion_pytorch_model.safetensors"),
                        ("vae", "diffusion_pytorch_model.safetensors"), ("text_encoder", "model.safetensors")):
        write_json(d / comp / "config.json", {"_class_name": comp})
        write_safetensors(d / comp / wname, {"w": ("F16", [2, 2])})
    write_json(d / "scheduler" / "scheduler_config.json", {"_class_name": "PNDMScheduler"})
    write_json(d / "tokenizer" / "vocab.json", {"a": 0})
    write_json(d / "tokenizer" / "tokenizer_config.json", {})
    return d


def test_diffusers_healthy(tmp_path: Path) -> None:
    r = check_diffusers(local_view(_pipe(tmp_path / "p")))
    assert r.status == "pass", r.evidence
    assert r.metrics["components"]["safety_checker"]["optional"] is True


def test_diffusers_missing_parts(tmp_path: Path) -> None:
    d = _pipe(tmp_path / "p")
    (d / "scheduler" / "config.json").write_text("{}")  # the wrong file name
    (d / "scheduler" / "scheduler_config.json").unlink()
    (d / "vae" / "diffusion_pytorch_model.safetensors").unlink()
    r = check_diffusers(local_view(d))
    assert r.status == "fail"
    assert any("scheduler_config.json is missing" in e for e in r.evidence)
    assert any("'vae' has no weights" in e for e in r.evidence)
    idx = json.loads((d / "model_index.json").read_text())
    write_json(d / "model_index.json", {**idx, "controlnet": ["diffusers", "ControlNetModel"]})
    assert any("'controlnet/' folder is missing" in e for e in check_diffusers(local_view(d)).evidence)


def test_diffusers_index_shards(tmp_path: Path) -> None:
    d = _pipe(tmp_path / "p")
    write_json(d / "unet" / "diffusion_pytorch_model.safetensors.index.json",
               {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors"}})
    r = check_diffusers(local_view(d))
    assert r.status == "fail" and any("missing shard" in e for e in r.evidence)


def test_diffusers_lora_repo(tmp_path: Path) -> None:
    d = tmp_path / "lora"
    write_safetensors(d / "pytorch_lora_weights.safetensors", {
        "unet.down.0.attn.to_q.lora_A.weight": ("F16", [4, 8]),
        "unet.down.0.attn.to_q.lora_B.weight": ("F16", [8, 4])})
    assert check_diffusers(local_view(d)).status == "pass"
    write_safetensors(d / "pytorch_lora_weights.safetensors", {"unet.down.0.attn.to_q.weight": ("F16", [8, 8])})
    assert check_diffusers(local_view(d)).status == "fail"


def test_diffusers_not_a_pipeline(tmp_path: Path) -> None:
    write_json(tmp_path / "x" / "config.json", {})
    assert check_diffusers(local_view(tmp_path / "x")).status == "fail"


# ------------------------------------------------------------------------------------------------ onnx (static)


def test_onnx_static(encoder_dir: Path) -> None:
    v = local_view(encoder_dir)
    assert check_onnx_static(v).status == "skipped"
    (encoder_dir / "onnx").mkdir()
    (encoder_dir / "onnx" / "model.onnx").write_bytes(b"\x08\x07")
    (encoder_dir / "onnx" / "config.json").write_bytes((encoder_dir / "config.json").read_bytes())
    assert check_onnx_static(local_view(encoder_dir)).status == "pass"
    cfg = json.loads((encoder_dir / "config.json").read_text())
    write_json(encoder_dir / "onnx" / "config.json", {**cfg, "hidden_size": 16})
    r = check_onnx_static(local_view(encoder_dir))
    assert r.status == "fail" and any("different network" in e for e in r.evidence)
    write_json(encoder_dir / "onnx" / "config.json", {**cfg, "transformers_version": "9.9"})
    assert check_onnx_static(local_view(encoder_dir)).status == "pass"
    _tokenizer_json(encoder_dir, {"a": 0}, [])
    write_json(encoder_dir / "onnx" / "tokenizer.json", {"model": {"vocab": {"b": 0}}})
    assert check_onnx_static(local_view(encoder_dir)).status == "warn"


# ------------------------------------------------------------------------------------------------ doctor (local)


def test_doctor_auto_selects_checks(tmp_path: Path, encoder_dir: Path) -> None:
    res = run_doctor(str(encoder_dir))
    assert [r.check for r in res] == ["inspect", "check-tokenizer", "check-pooling"]
    res = run_doctor(str(_gptq(tmp_path / "q")))
    assert "check-quant-config" in [r.check for r in res] and "check-serving" in [r.check for r in res]
    res = run_doctor(str(_pipe(tmp_path / "p")))
    assert [r.check for r in res] == ["inspect", "check-diffusers"]


def test_doctor_explicit_checks_and_errors(encoder_dir: Path) -> None:
    res = run_doctor(str(encoder_dir), checks=["pooling"], expected_pooling="mean")
    assert [(r.check, r.status) for r in res] == [("check-pooling", "fail")]
    assert parse_checks("vllm, quant") == ["serving", "quant"]
    assert parse_checks("auto") is None and len(parse_checks("all") or []) == 8
    with pytest.raises(DoctorInputError):
        parse_checks("bogus")
    with pytest.raises(DoctorInputError):
        run_doctor("not a repo id and not a path")
