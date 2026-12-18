"""GitHub Actions entry point used by ``action.yml``: ``python -m thaki_model_doctor.gha``.

Reads the command from ``TMD_COMMAND`` (split with shell rules, never evaluated by a shell), runs it, writes JSON and
HTML reports into ``TMD_REPORT_DIR``, appends a Markdown table to the job summary and sets the step outputs
``status``, ``exit-code``, ``json`` and ``html``. It always exits 0 so the report can be uploaded first; the action's
last step re-raises ``exit-code``.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from .cli import EXIT_USAGE, execute
from .report import render_markdown
from .result import worst


def _append(path_var: str, text: str) -> None:
    path = os.environ.get(path_var)
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)


def _escape(text: str) -> str:
    """Escape a workflow-command message so untrusted text cannot start a new command."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main() -> int:
    raw = os.environ.get("TMD_COMMAND", "").strip()
    report_dir = Path(os.environ.get("TMD_REPORT_DIR", "model-doctor-report"))
    strict = os.environ.get("TMD_STRICT", "false").lower() in ("1", "true", "yes")
    try:
        argv = shlex.split(raw)
    except ValueError as exc:
        print(f"::error::cannot parse command: {exc}", file=sys.stderr)
        argv = []
    if argv and argv[0] == "thaki-model-doctor":
        argv = argv[1:]
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path, html_path = report_dir / "report.json", report_dir / "report.html"
    if not argv:
        code, results = EXIT_USAGE, []
        print("::error::the 'command' input is empty", file=sys.stderr)
    else:
        flags = ["--strict"] if strict else []
        try:
            code, results = execute([*flags, *argv, "-o", str(json_path), "-o", str(html_path)])
        except SystemExit as exc:  # argparse usage errors
            code, results = (exc.code if isinstance(exc.code, int) else EXIT_USAGE), []
    status = worst([r.status for r in results]) if results else "error"
    _append("GITHUB_OUTPUT", f"status={status}\nexit-code={code}\njson={json_path}\nhtml={html_path}\n")
    title = f"### thaki-model-doctor: `{status}` (exit {code})\n\n"
    _append("GITHUB_STEP_SUMMARY", title + (render_markdown(results) if results else "No results.\n") + "\n")
    for r in results:
        level = {"fail": "error", "warn": "warning"}.get(r.status)
        if level:
            print(f"::{level} title=thaki-model-doctor {_escape(r.check)}::{_escape(r.summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
