"""``check-serving`` (static): will vLLM (and similar servers) serve this checkpoint the way it was meant to be?

Reads ``config.json``, ``generation_config.json`` and ``tokenizer_config.json`` only. It mirrors how vLLM derives the
maximum model length (``max_position_embeddings`` and friends, scaled by ``rope_scaling``) so a ``--max-model-len``
that the server would reject, or a RoPE configuration that scales twice, is caught before a GPU is allocated.
"""

from __future__ import annotations

from typing import Any

from .result import FAIL, STATIC, WARN, CheckResult
from .view import ModelView

# Keys vLLM reads, in order, to find the position limit of a config.
_LEN_KEYS = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "max_sequence_length",
             "max_seq_length", "seq_len", "model_max_length")
_ROPE_FACTOR_TYPES = {"linear", "dynamic", "yarn", "longrope", "llama3", "su", "deepseek_yarn", "ntk"}
# vLLM does not multiply the length by the factor for these: the scaling is applied inside the rotary embedding.
_NO_LEN_SCALING = {"longrope", "llama3", "su", "mrope", "default"}


def _text_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    for k in ("text_config", "llm_config", "language_config"):
        sub = cfg.get(k)
        if isinstance(sub, dict) and any(x in sub for x in _LEN_KEYS):
            return sub
    return cfg


def derived_max_len(cfg: dict[str, Any]) -> tuple[int | None, str, dict[str, Any] | None]:
    """``(length, explanation, rope_scaling)`` the way vLLM derives the default ``max_model_len``."""
    t = _text_cfg(cfg)
    base, key = None, None
    for k in _LEN_KEYS:
        v = t.get(k)
        if isinstance(v, int) and v > 0:
            base, key = (v, k) if base is None or v < base else (base, key)
    if base is None:
        return None, "no position limit in config.json", None
    rs = t.get("rope_scaling") or t.get("rope_parameters")
    if not isinstance(rs, dict):
        return base, f"{key}={base}", None
    typ = str(rs.get("rope_type") or rs.get("type") or "default")
    factor = rs.get("factor")
    if typ in _NO_LEN_SCALING or not isinstance(factor, (int, float)):
        return base, f"{key}={base} (rope_scaling {typ}: not scaled)", rs
    if typ == "yarn" and isinstance(rs.get("original_max_position_embeddings"), int):
        orig = rs["original_max_position_embeddings"]
        return int(orig * factor), f"original_max_position_embeddings {orig} x yarn factor {factor}", rs
    return int(base * factor), f"{key} {base} x {typ} factor {factor}", rs


def check_serving(v: ModelView, max_model_len: int | None = None) -> CheckResult:
    r = CheckResult(check="check-serving", kind=STATIC, target=v.target)
    cfg = v.json_or_empty("config.json")
    if not isinstance(cfg, dict) or not cfg:
        r.worsen(FAIL, "no readable config.json: a server cannot pick a model class")
        r.summary = "no config.json"
        return r
    t = _text_cfg(cfg)
    derived, how, rs = derived_max_len(cfg)
    r.metrics.update({"derived_max_model_len": derived, "derivation": how, "requested_max_model_len": max_model_len,
                      "architectures": cfg.get("architectures"), "rope_scaling": rs})

    if not cfg.get("architectures"):
        r.worsen(WARN, "config.json has no 'architectures'; vLLM selects the implementation from it")
    if cfg.get("auto_map"):
        r.worsen(WARN, "config.auto_map: serving needs --trust-remote-code, which runs the repository's Python code")
    if not (cfg.get("torch_dtype") or cfg.get("dtype") or t.get("torch_dtype") or t.get("dtype")):
        r.worsen(WARN, "no torch_dtype/dtype in config.json: '--dtype auto' cannot read the trained precision")
    if derived is None:
        r.worsen(WARN, "no max_position_embeddings (or equivalent): the server cannot derive max_model_len; pass "
                       "--max-model-len explicitly")

    if isinstance(rs, dict):
        typ, legacy = rs.get("rope_type"), rs.get("type")
        if typ and legacy and typ != legacy:
            r.worsen(FAIL, f"rope_scaling.rope_type={typ!r} but rope_scaling.type={legacy!r}; libraries read "
                           "different keys and apply different scaling")
        kind = str(typ or legacy or "")
        factor = rs.get("factor")
        if not kind:
            r.worsen(FAIL, "rope_scaling has no rope_type/type")
        elif kind in _ROPE_FACTOR_TYPES and kind not in ("longrope", "su"):
            if not isinstance(factor, (int, float)):
                r.worsen(FAIL, f"rope_scaling type {kind!r} without a numeric factor")
            elif factor <= 1:
                r.worsen(WARN, f"rope_scaling factor {factor} <= 1 does not extend the context")
        if kind == "yarn":
            orig = rs.get("original_max_position_embeddings")
            mpe = t.get("max_position_embeddings")
            if orig is None:
                r.worsen(WARN, "yarn rope_scaling without original_max_position_embeddings: vLLM multiplies "
                               f"max_position_embeddings by the factor ({derived}); make sure "
                               "max_position_embeddings is the pre-scaling length")
            elif isinstance(mpe, int) and isinstance(orig, int) and mpe < orig:
                r.worsen(FAIL, f"original_max_position_embeddings {orig} > max_position_embeddings {mpe}")
        if kind in ("longrope", "su"):
            for k in ("short_factor", "long_factor"):
                if not isinstance(rs.get(k), list):
                    r.worsen(FAIL, f"{kind} rope_scaling without a '{k}' list")
        if kind == "llama3":
            for k in ("low_freq_factor", "high_freq_factor", "original_max_position_embeddings"):
                if k not in rs:
                    r.worsen(FAIL, f"llama3 rope_scaling without '{k}'")

    if max_model_len is not None and derived is not None and max_model_len > derived:
        r.worsen(FAIL, f"--max-model-len {max_model_len} exceeds the derived limit {derived} ({how}); vLLM refuses "
                       "it unless VLLM_ALLOW_LONG_MAX_MODEL_LEN=1, and quality past the trained length is unknown")
    sw = t.get("sliding_window")
    if isinstance(sw, int) and max_model_len and max_model_len > sw and not t.get("use_sliding_window", True):
        r.note(f"sliding_window {sw} is disabled (use_sliding_window=false); full attention up to {max_model_len}")

    tok = v.json_or_empty("tokenizer_config.json")
    mml = tok.get("model_max_length") if isinstance(tok, dict) else None
    if isinstance(mml, int) and derived and mml < 10 ** 12 and mml > derived:
        r.worsen(WARN, f"tokenizer model_max_length {mml} > derived max_model_len {derived}")

    gen = v.json_or_empty("generation_config.json")
    causal = any(str(a).endswith(("ForCausalLM", "ForConditionalGeneration")) for a in cfg.get("architectures") or [])
    if not v.has("generation_config.json"):
        if causal:
            r.worsen(WARN, "no generation_config.json: vLLM (--generation-config auto) has no model defaults for "
                           "sampling or stop tokens; clients get server defaults")
    elif isinstance(gen, dict):
        ge, ce = gen.get("eos_token_id"), cfg.get("eos_token_id", t.get("eos_token_id"))
        gs = set(ge if isinstance(ge, list) else [ge]) - {None}
        cs = set(ce if isinstance(ce, list) else [ce]) - {None}
        r.metrics["eos_token_ids"] = {"generation_config": sorted(gs), "config": sorted(cs)}
        if gs and cs and not (gs & cs):
            r.worsen(WARN, f"generation_config eos_token_id {sorted(gs)} shares nothing with config eos_token_id "
                           f"{sorted(cs)}: generation may not stop where the model was trained to stop")
        if gen.get("do_sample") is False and any(k in gen for k in ("temperature", "top_p", "top_k")):
            r.note("generation_config sets sampling parameters with do_sample=false; vLLM still applies them as "
                   "request defaults")
    if causal and isinstance(tok, dict) and not tok.get("chat_template") and not v.has("chat_template.jinja") \
            and not v.has("chat_template.json"):
        r.note("no chat template (tokenizer_config.chat_template or chat_template.jinja): the chat endpoint "
               "needs --chat-template")
    r.summary = f"derived max_model_len {derived} ({how})" + (
        f", requested {max_model_len}" if max_model_len else "")
    return r
