"""``thaki-model-doctor`` command line.

Exit codes: 0 = pass, warn or skipped; 1 = fail (or warn with --strict); 2 = usage error or unreadable input.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from . import runtime_checks as rt
from . import static_checks as st
from .io import DoctorInputError
from .result import FAIL, WARN, CheckResult, worst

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
    c.add_argument("--strict", action="store_true", default=argparse.SUPPRESS,
                   help="treat warn as failure in the exit code")
    c.add_argument("--format", choices=["json", "html"], default=argparse.SUPPRESS,
                   help="what to print on stdout (default: json)")
    c.add_argument("-o", "--output", action="append", default=argparse.SUPPRESS, metavar="FILE",
                   help="also write the report to FILE; .html gives HTML, anything else JSON (repeatable)")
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

    s = add("check-lora", "adapter keys and shapes vs base model parameter names")
    s.add_argument("adapter")
    s.add_argument("base")
    s.add_argument("--min-match", type=float, default=1.0)

    s = add("check-revision", "pinned revision / sha256 vs files on disk")
    s.add_argument("model_dir")
    s.add_argument("--expected-revision")
    s.add_argument("--manifest")
    s.add_argument("--online", metavar="REPO_ID", help="fetch LFS sha256 from the Hugging Face Hub (network)")

    s = add("check-quant", "rank correlation of quantised vs reference scores")
    s.add_argument("reference")
    s.add_argument("quantized")
    s.add_argument("--min-spearman", type=float, default=rt.DEFAULT_MIN_SPEARMAN)
    s.add_argument("--fail-below", type=float, default=rt.DEFAULT_FAIL_SPEARMAN)
    return p


def run(args: argparse.Namespace) -> list[CheckResult]:
    c = args.cmd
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
                           args.opset)
    if c == "check-lora":
        return [st.check_lora(args.adapter, args.base, args.min_match)]
    if c == "check-revision":
        return [st.check_revision(args.model_dir, args.expected_revision, args.manifest, args.online)]
    if c == "check-quant":
        return [rt.check_quant(args.reference, args.quantized, args.min_spearman, args.fail_below)]
    raise AssertionError(c)


def exit_code(results: list[CheckResult], strict: bool) -> int:
    status = worst([r.status for r in results])
    return EXIT_FAIL if status == FAIL or (strict and status == WARN) else EXIT_OK


def render(results: list[CheckResult], fmt: str, command: str = "") -> str:
    if fmt == "html":
        from .report import render_html

        return render_html(results, command=command, version=__version__)
    payload = results[0].to_dict() if len(results) == 1 else [r.to_dict() for r in results]
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"


def execute(argv: Sequence[str] | None = None) -> tuple[int, list[CheckResult]]:
    """Run the CLI and return ``(exit code, results)``. Used by :func:`main` and the GitHub Action wrapper."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    # Defaults are applied here, not with set_defaults: the option actions are shared with every subparser.
    args.strict = getattr(args, "strict", False)
    args.format = getattr(args, "format", "json")
    args.output = getattr(args, "output", [])
    try:
        results = run(args)
    except (DoctorInputError, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return EXIT_USAGE, []
    command = "thaki-model-doctor " + " ".join(shlex.quote(a) for a in argv)
    sys.stdout.write(render(results, args.format, command))
    for out in args.output:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(results, "html" if path.suffix.lower() in (".html", ".htm") else "json", command),
                        encoding="utf-8")
    return exit_code(results, args.strict), results


def main(argv: Sequence[str] | None = None) -> int:
    return execute(argv)[0]


if __name__ == "__main__":
    raise SystemExit(main())
