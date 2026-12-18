"""``thaki-model-doctor`` command line.

Exit codes: 0 = pass, warn or skipped; 1 = fail (or warn with --fail-on warn / --strict); 2 = usage error or
unreadable input.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from . import runtime_checks as rt
from . import static_checks as st
from .io import DoctorInputError
from .result import FAIL, WARN, CheckResult, worst
from .security import redact

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def _bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "on"):
        return True
    if s.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true/false")


def _common() -> argparse.ArgumentParser:
    """Output options accepted both before and after the subcommand."""
    c = argparse.ArgumentParser(add_help=False)
    c.add_argument("--fail-on", choices=["fail", "warn"], default=argparse.SUPPRESS,
                   help="lowest status that makes the exit code 1 (default: fail)")
    c.add_argument("--strict", action="store_true", default=argparse.SUPPRESS,
                   help="same as --fail-on warn")
    c.add_argument("--format", choices=["json", "html", "markdown"], default=argparse.SUPPRESS,
                   help="what to print on stdout (default: json)")
    c.add_argument("-o", "--output", action="append", default=argparse.SUPPRESS, metavar="FILE",
                   help="also write the report to FILE; .html gives HTML, .md Markdown, anything else JSON "
                        "(repeatable)")
    c.add_argument("--no-network", action="store_true", default=argparse.SUPPRESS,
                   help="never touch the network; Hub answers come from the HF cache or this tool's cache only")
    return c


_POOLINGS = ["cls", "mean", "max", "lasttoken", "weightedmean", "mean_sqrt_len"]


def build_parser() -> argparse.ArgumentParser:
    common = _common()
    p = argparse.ArgumentParser(prog="thaki-model-doctor", description=__doc__, parents=[common],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_, description=help_, parents=[common])

    s = add("doctor", "run every applicable check on a local model directory or a Hugging Face repo id; metadata "
                      "only unless --with-weights")
    s.add_argument("target", help="local model directory, or a Hugging Face repo id (org/name)")
    s.add_argument("--revision", help="branch, tag or commit (Hub: default main; local: expected commit)")
    s.add_argument("--checks", default="auto",
                   help="comma list of inspect, tokenizer, pooling, quant, serving (alias vllm), diffusers, onnx, "
                        "revision; or auto (default) or all")
    s.add_argument("--expected-pooling", choices=_POOLINGS)
    s.add_argument("--expected-normalize", type=_bool)
    s.add_argument("--expected-query-prefix")
    s.add_argument("--eval-max-length", type=int)
    s.add_argument("--max-model-len", type=int, help="the --max-model-len you will serve with (serving check)")
    s.add_argument("--with-weights", action="store_true",
                   help="allow checks that need weights (ONNX vs PyTorch outputs, sha256 of every weight file); "
                        "downloads them for a Hub repo (HF cache, needs huggingface_hub)")
    s.add_argument("--max-download-mb", type=int, default=2048, help="refuse --with-weights downloads above this")
    s.add_argument("--trust-remote-code", action="store_true",
                   help="DANGEROUS: let --with-weights load models that ship their own Python code")
    s.add_argument("--save-dir", help="keep the metadata files fetched from the Hub in this directory")

    s = add("check-serving", "vLLM serving config: derived max_model_len vs --max-model-len, rope_scaling, "
                             "generation_config, dtype, architectures")
    s.add_argument("model_dir")
    s.add_argument("--max-model-len", type=int)

    s = add("check-diffusers", "Diffusers pipeline: model_index.json components, scheduler/tokenizer/config/weight "
                               "files, LoRA tensor names")
    s.add_argument("model_dir")

    s = add("inspect", "safetensors headers, dtypes, shards, config (no tensor bodies); --remote audits a Hub repo "
                       "before download")
    s.add_argument("path", nargs="?", help="local model directory or .safetensors file")
    s.add_argument("--remote", metavar="REPO_ID", help="Hugging Face repo id: fetch only metadata JSON (network)")
    s.add_argument("--revision", default="main", help="branch, tag or commit for --remote (default: main)")
    s.add_argument("--expected-pooling", choices=_POOLINGS)
    s.add_argument("--expected-normalize", type=_bool)
    s.add_argument("--expected-query-prefix")
    s.add_argument("--eval-max-length", type=int)
    s.add_argument("--save-dir", help="keep the metadata files fetched by --remote in this directory")

    s = add("check-pooling", "what sentence-transformers will do vs the model's pooling contract")
    s.add_argument("model_dir")
    s.add_argument("--expected", choices=_POOLINGS)
    s.add_argument("--expected-normalize", type=_bool)
    s.add_argument("--expected-query-prefix")

    s = add("check-tokenizer", "declared truncation lengths vs the evaluated max length")
    s.add_argument("model_dir")
    s.add_argument("--eval-max-length", type=int)
    s.add_argument("--runtime", action="store_true",
                   help="also encode with tokenizer.json via the tokenizers library (needs tokenizers)")

    s = add("check-buffers", "non-persistent buffers (position ids, rotary tables)")
    s.add_argument("--npz", help="buffers dumped from a loaded model (runtime check)")
    s.add_argument("--model-dir", help="static hint from config + weights")
    s.add_argument("--rope-base", type=float)
    s.add_argument("--rope-dim", type=int)

    s = add("check-onnx-parity", "compare two output files (e.g. PyTorch vs ONNX)")
    s.add_argument("reference")
    s.add_argument("candidate")
    s.add_argument("--mode", choices=["embedder", "reranker"], default="embedder")
    s.add_argument("--min-cos", type=float, default=rt.DEFAULT_MIN_COS)
    s.add_argument("--max-logit-diff", type=float, default=rt.DEFAULT_MAX_LOGIT_DIFF)

    s = add("verify-onnx", "load a local model in PyTorch, export or load ONNX, compare outputs, benchmark CPU "
                           "latency and memory (needs the onnx extra)")
    s.add_argument("model_dir")
    s.add_argument("--onnx", help="existing ONNX graph to test instead of exporting one")
    s.add_argument("--mode", choices=["embedder", "reranker"], default="embedder")
    s.add_argument("--inputs", help="text file: one text per line, or 'query<TAB>document' for --mode reranker")
    s.add_argument("--max-length", type=int, default=128)
    s.add_argument("--pooling", choices=["auto", "cls", "mean", "max", "lasttoken", "mean_sqrt_len"], default="auto")
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--warmup", type=int, default=3)
    s.add_argument("--threads", type=int)
    s.add_argument("--max-params", type=int, default=None, help="refuse to load larger models (default 1e9)")
    s.add_argument("--min-cos", type=float, default=rt.DEFAULT_MIN_COS)
    s.add_argument("--max-logit-diff", type=float, default=rt.DEFAULT_MAX_LOGIT_DIFF)
    s.add_argument("--max-p95-ms", type=float, help="fail when ONNX Runtime p95 latency exceeds this")
    s.add_argument("--max-rss-mb", type=float, help="fail when the process peak RSS exceeds this")
    s.add_argument("--save-onnx", help="keep the exported graph at this path")
    s.add_argument("--opset", type=int, default=17)
    s.add_argument("--trust-remote-code", action="store_true",
                   help="DANGEROUS: load models that ship their own Python code (config.auto_map)")

    s = add("check-lora", "adapter keys and shapes vs base model parameter names")
    s.add_argument("adapter")
    s.add_argument("base")
    s.add_argument("--min-match", type=float, default=1.0)

    s = add("check-revision", "pinned revision / sha256 vs files on disk")
    s.add_argument("model_dir")
    s.add_argument("--expected-revision")
    s.add_argument("--manifest")
    s.add_argument("--online", metavar="REPO_ID", help="fetch LFS sha256 from the Hugging Face Hub (network)")

    s = add("check-quant", "MODEL_DIR: quantization metadata vs tensors (static); REFERENCE QUANTIZED: rank "
                           "correlation of quantised vs reference scores (runtime)")
    s.add_argument("paths", nargs="+", metavar="PATH", help="MODEL_DIR, or REFERENCE QUANTIZED score files")
    s.add_argument("--min-spearman", type=float, default=rt.DEFAULT_MIN_SPEARMAN)
    s.add_argument("--fail-below", type=float, default=rt.DEFAULT_FAIL_SPEARMAN)
    return p


def run(args: argparse.Namespace) -> list[CheckResult]:
    c = args.cmd
    if c == "doctor":
        from .doctor import parse_checks, run_doctor

        if args.trust_remote_code:
            from .security import warn_trust_remote_code

            warn_trust_remote_code()
        return run_doctor(args.target, args.revision, parse_checks(args.checks), args.expected_pooling,
                          args.expected_normalize, args.expected_query_prefix, args.eval_max_length,
                          args.max_model_len, args.with_weights, args.trust_remote_code, args.max_download_mb,
                          args.save_dir)
    if c == "check-serving":
        from .serving_checks import check_serving
        from .view import local_view

        return [check_serving(local_view(args.model_dir, with_tensors=False), args.max_model_len)]
    if c == "check-diffusers":
        from .diffusers_checks import check_diffusers
        from .view import local_view

        return [check_diffusers(local_view(args.model_dir))]
    if c == "inspect":
        if args.remote:
            from .remote_checks import inspect_remote

            return inspect_remote(args.remote, args.revision, args.expected_pooling, args.expected_normalize,
                                  args.expected_query_prefix, args.eval_max_length, args.save_dir)
        if not args.path:
            raise DoctorInputError("inspect needs a local path or --remote REPO_ID")
        return [st.inspect_model(args.path)]
    if c == "check-pooling":
        return [st.check_pooling(args.model_dir, args.expected, args.expected_normalize, args.expected_query_prefix)]
    if c == "check-tokenizer":
        out = [st.check_tokenizer(args.model_dir, args.eval_max_length)]
        if args.runtime:
            out.append(rt.check_tokenizer_runtime(args.model_dir, args.eval_max_length))
        return out
    if c == "check-buffers":
        out = []
        if args.model_dir:
            out.append(rt.static_buffer_hint(args.model_dir))
        if args.npz:
            out.append(rt.check_buffers_file(args.npz, args.rope_base, args.rope_dim))
        if not out:
            raise DoctorInputError("check-buffers needs --npz and/or --model-dir")
        return out
    if c == "check-onnx-parity":
        return [rt.check_onnx_parity(args.reference, args.candidate, args.mode, args.min_cos, args.max_logit_diff)]
    if c == "verify-onnx":
        from .bench import DEFAULT_MAX_PARAMS, verify_onnx

        return verify_onnx(args.model_dir, args.onnx, args.mode, args.inputs, args.max_length, args.runs,
                           args.warmup, args.threads, args.max_params or DEFAULT_MAX_PARAMS, args.pooling,
                           args.min_cos, args.max_logit_diff, args.save_onnx, args.max_p95_ms, args.max_rss_mb,
                           args.opset, args.trust_remote_code)
    if c == "check-lora":
        return [st.check_lora(args.adapter, args.base, args.min_match)]
    if c == "check-revision":
        return [st.check_revision(args.model_dir, args.expected_revision, args.manifest, args.online)]
    if c == "check-quant":
        if len(args.paths) == 1:
            from .quant_checks import check_quant_config
            from .view import local_view

            return [check_quant_config(local_view(args.paths[0]))]
        if len(args.paths) == 2:
            return [rt.check_quant(args.paths[0], args.paths[1], args.min_spearman, args.fail_below)]
        raise DoctorInputError("check-quant takes MODEL_DIR, or REFERENCE QUANTIZED")
    raise AssertionError(c)


def exit_code(results: list[CheckResult], strict: bool | str) -> int:
    """``strict`` is True/"warn" (warn fails) or False/"fail" (only fail fails)."""
    warn_fails = strict is True or strict == "warn"
    status = worst([r.status for r in results])
    return EXIT_FAIL if status == FAIL or (warn_fails and status == WARN) else EXIT_OK


def render(results: list[CheckResult], fmt: str, command: str = "") -> str:
    """Render a report. Every format passes through :func:`redact`."""
    if fmt == "html":
        from .report import render_html

        text = render_html(results, command=command, version=__version__)
    elif fmt == "markdown":
        from .report import render_markdown_report

        text = render_markdown_report(results, command=command, version=__version__)
    else:
        payload = results[0].to_dict() if len(results) == 1 else [r.to_dict() for r in results]
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    return redact(text)


def _format_for(path: Path) -> str:
    suffix = path.suffix.lower()
    return "html" if suffix in (".html", ".htm") else "markdown" if suffix in (".md", ".markdown") else "json"


def execute(argv: Sequence[str] | None = None) -> tuple[int, list[CheckResult]]:
    """Run the CLI and return ``(exit code, results)``. Used by :func:`main` and the GitHub Action wrapper."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    # Defaults are applied here, not with set_defaults: the option actions are shared with every subparser.
    fail_on = getattr(args, "fail_on", None) or ("warn" if getattr(args, "strict", False) else "fail")
    args.format = getattr(args, "format", "json")
    args.output = getattr(args, "output", [])
    previous = os.environ.get("TMD_OFFLINE")
    if getattr(args, "no_network", False):
        os.environ["TMD_OFFLINE"] = "1"
    try:
        results = run(args)
    except (DoctorInputError, OSError, ValueError) as exc:
        print(redact(json.dumps({"error": str(exc)})), file=sys.stderr)
        return EXIT_USAGE, []
    finally:
        if previous is None:
            os.environ.pop("TMD_OFFLINE", None)
        else:
            os.environ["TMD_OFFLINE"] = previous
    command = "thaki-model-doctor " + " ".join(shlex.quote(a) for a in argv)
    sys.stdout.write(render(results, args.format, command))
    for out in args.output:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(results, _format_for(path), command), encoding="utf-8")
    return exit_code(results, fail_on), results


def main(argv: Sequence[str] | None = None) -> int:
    return execute(argv)[0]


if __name__ == "__main__":
    raise SystemExit(main())
