"""GitHub Actions entry point used by ``action.yml``: ``python -m thaki_model_doctor.gha``.

Inputs arrive as environment variables (never interpolated into a shell):

- ``TMD_MODEL``, ``TMD_REVISION``, ``TMD_CHECKS``, ``TMD_ARGS``, ``TMD_MAX_MODEL_LEN``, ``TMD_WITH_WEIGHTS``,
  ``TMD_NO_NETWORK``: build ``thaki-model-doctor doctor <model> ...``.
- ``TMD_COMMAND``: a full command line instead (the v0.1 interface), split with shell rules, never run by a shell.
- ``TMD_FAIL_ON`` (``fail``/``warn``; ``TMD_STRICT=true`` is the old spelling of ``warn``), ``TMD_FORMAT``
  (``json``/``markdown``/``html``: the report the ``report`` output points to), ``TMD_REPORT_DIR``.

It writes ``report.json``, ``report.md`` and ``report.html``, appends the Markdown table to the job summary, emits one
annotation per fail/warn result, and sets the outputs ``status``, ``exit-code``, ``report``, ``json``, ``markdown``
and ``html``. It always exits 0 so the report can be uploaded first; the action's last step re-raises ``exit-code``.
Secrets never reach the outputs: every text goes through :func:`thaki_model_doctor.security.redact`.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from .cli import EXIT_USAGE, execute
from .report import render_markdown
from .result import worst
from .security import redact


def _append(path_var: str, text: str) -> None:
    path = os.environ.get(path_var)
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)


def _escape(text: str) -> str:
    """Escape a workflow-command message so untrusted text cannot start a new command."""
    return redact(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def build_argv() -> list[str]:
    """The CLI arguments for this step, from the action inputs. Raises ValueError on unparsable input."""
    raw = os.environ.get("TMD_COMMAND", "").strip()
    if raw:
        argv = shlex.split(raw)
        return argv[1:] if argv and argv[0] == "thaki-model-doctor" else argv
    model = os.environ.get("TMD_MODEL", "").strip()
    if not model:
        return []
    argv = ["doctor", model]
    if os.environ.get("TMD_REVISION", "").strip():
        argv += ["--revision", os.environ["TMD_REVISION"].strip()]
    argv += ["--checks", os.environ.get("TMD_CHECKS", "").strip() or "auto"]
    if os.environ.get("TMD_MAX_MODEL_LEN", "").strip():
        argv += ["--max-model-len", os.environ["TMD_MAX_MODEL_LEN"].strip()]
    if _true("TMD_WITH_WEIGHTS"):
        argv.append("--with-weights")
    argv += shlex.split(os.environ.get("TMD_ARGS", ""))
    return argv


def main() -> int:
    report_dir = Path(os.environ.get("TMD_REPORT_DIR", "model-doctor-report"))
    fail_on = "warn" if _true("TMD_STRICT") else (os.environ.get("TMD_FAIL_ON", "").strip().lower() or "fail")
    fmt = os.environ.get("TMD_FORMAT", "markdown").strip().lower() or "markdown"
    token = os.environ.get("HF_TOKEN", "").strip()
    if token and os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::add-mask::{token}")  # the runner hides it from every later log line
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": report_dir / "report.json", "markdown": report_dir / "report.md",
             "html": report_dir / "report.html"}
    code, results = EXIT_USAGE, []
    try:
        argv = build_argv()
    except ValueError as exc:
        print(f"::error::cannot parse the action inputs: {_escape(str(exc))}", file=sys.stderr)
        argv = []
    if fail_on not in ("fail", "warn"):
        print(f"::error::fail-on must be 'fail' or 'warn', got {_escape(fail_on)!r}", file=sys.stderr)
        argv = []
    if fmt not in paths:
        print(f"::error::format must be json, markdown or html, got {_escape(fmt)!r}", file=sys.stderr)
        argv = []
    if not argv:
        print("::error::set the 'model' input (or the legacy 'command' input)", file=sys.stderr)
    else:
        flags = ["--fail-on", fail_on, "--format", fmt]
        if _true("TMD_NO_NETWORK"):
            flags.append("--no-network")
        outs = [x for p in paths.values() for x in ("-o", str(p))]
        try:
            code, results = execute([*flags, *argv, *outs])
        except SystemExit as exc:  # argparse usage errors
            code, results = (exc.code if isinstance(exc.code, int) else EXIT_USAGE), []
    status = worst([r.status for r in results]) if results else "error"
    report = paths.get(fmt, paths["json"])
    _append("GITHUB_OUTPUT", f"status={status}\nexit-code={code}\nreport={report}\njson={paths['json']}\n"
                             f"markdown={paths['markdown']}\nhtml={paths['html']}\n")
    target = os.environ.get("TMD_MODEL", "").strip()
    title = f"### thaki-model-doctor: `{status}` (exit {code}, fail-on {fail_on})" + (
        f" for `{target}`" if target else "") + "\n\n"
    _append("GITHUB_STEP_SUMMARY", redact(title + (render_markdown(results) if results else "No results.\n") + "\n"))
    for r in results:
        level = {"fail": "error", "warn": "warning"}.get(r.status)
        if level:
            print(f"::{level} title=thaki-model-doctor {_escape(r.check)}::{_escape(r.summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
