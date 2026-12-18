"""Release checks for Hugging Face models: embedders, rerankers, LLMs (incl. quantized and LoRA) and Diffusers.

Every check returns a :class:`CheckResult` with ``status`` (pass/warn/fail/skipped) and ``kind`` (static/runtime).
"""

from .result import FAIL, PASS, RUNTIME, SKIPPED, STATIC, WARN, CheckResult
from .runtime_checks import (
    check_buffers_file,
    check_buffers_module,
    check_onnx_parity,
    check_quant,
    check_tokenizer_runtime,
    dump_nonpersistent_buffers,
    static_buffer_hint,
)
from .static_checks import check_lora, check_pooling, check_revision, check_tokenizer, inspect_model

__version__ = "0.2.0"

__all__ = [
    "CheckResult", "PASS", "WARN", "FAIL", "SKIPPED", "STATIC", "RUNTIME",
    "inspect_model", "check_pooling", "check_tokenizer", "check_lora", "check_revision",
    "check_onnx_parity", "check_quant", "check_buffers_module", "check_buffers_file",
    "dump_nonpersistent_buffers", "static_buffer_hint", "check_tokenizer_runtime",
    "inspect_remote", "verify_onnx", "render_html",
    "run_doctor", "check_quant_config", "check_serving", "check_diffusers", "local_view", "remote_view",
]

_LAZY = {
    "run_doctor": "doctor", "check_quant_config": "quant_checks", "check_serving": "serving_checks",
    "check_diffusers": "diffusers_checks", "local_view": "view", "remote_view": "view",
}


def __getattr__(name: str):  # lazy: these pull in network or heavy optional code
    if name == "inspect_remote":
        from .remote_checks import inspect_remote

        return inspect_remote
    if name == "verify_onnx":
        from .bench import verify_onnx

        return verify_onnx
    if name == "render_html":
        from .report import render_html

        return render_html
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)
