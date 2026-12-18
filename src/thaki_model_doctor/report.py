"""Self-contained HTML report: one file, inline CSS, no scripts, fonts, images or network requests.

Every value from a result is HTML-escaped (model files are untrusted input, and their names and config values end up
in the report). The raw JSON is embedded in a ``<script type="application/json">`` block with ``<`` escaped, so it
cannot close the element; it is data for tooling, never executed.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

from .result import CheckResult, worst

_COLORS = {"pass": "#1a7f37", "warn": "#9a6700", "fail": "#cf222e", "skipped": "#6e7781"}

_CSS = """
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;margin:0;color:#1f2328;
background:#f6f8fa}
main{max-width:1100px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}
.meta{color:#59636e;margin-bottom:20px}
.badge{display:inline-block;padding:1px 10px;border-radius:12px;color:#fff;font-weight:600;font-size:12px;
text-transform:uppercase;letter-spacing:.03em}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #d1d9e0;border-radius:6px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #d1d9e0;vertical-align:top}
th{background:#f6f8fa;font-weight:600}
section{background:#fff;border:1px solid #d1d9e0;border-radius:6px;margin:16px 0;padding:12px 16px}
section h2{font-size:16px;margin:0 0 6px}
ul{margin:6px 0;padding-left:20px}
li.fail{color:#cf222e}li.warn{color:#9a6700}
pre{background:#f6f8fa;border:1px solid #d1d9e0;border-radius:6px;padding:10px;overflow:auto;font-size:12px;
max-height:420px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
details summary{cursor:pointer;color:#0969da}
"""


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _badge(status: str) -> str:
    return f'<span class="badge" style="background:{_COLORS.get(status, "#6e7781")}">{_e(status)}</span>'


def _li(line: str) -> str:
    cls = "fail" if line.startswith("[fail]") else "warn" if line.startswith("[warn]") else ""
    return f'<li class="{cls}">{_e(line)}</li>'


def render_html(results: list[CheckResult], command: str = "", version: str = "") -> str:
    """Render results as a standalone HTML document."""
    overall = worst([r.status for r in results])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    rows = "".join(
        f"<tr><td><a href=\"#r{i}\"><code>{_e(r.check)}</code></a></td><td>{_e(r.kind)}</td>"
        f"<td>{_badge(r.status)}</td><td>{_e(r.summary)}</td><td><code>{_e(r.target or '')}</code></td></tr>"
        for i, r in enumerate(results))
    sections = []
    for i, r in enumerate(results):
        ev = "".join(_li(x) for x in r.evidence) or "<li>no findings</li>"
        metrics = json.dumps(r.metrics, indent=2, ensure_ascii=False, default=str)
        sections.append(
            f'<section id="r{i}"><h2><code>{_e(r.check)}</code> {_badge(r.status)}</h2>'
            f"<div>{_e(r.summary)}</div><ul>{ev}</ul>"
            f"<details><summary>metrics</summary><pre><code>{_e(metrics)}</code></pre></details></section>")
    raw = json.dumps([r.to_dict() for r in results], ensure_ascii=False, default=str)
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>thaki-model-doctor: {_e(overall)}</title><style>{_CSS}</style></head><body><main>"
        f"<h1>thaki-model-doctor report {_badge(overall)}</h1>"
        f"<div class=\"meta\">{_e(stamp)} &middot; version {_e(version)}"
        + (f" &middot; <code>{_e(command)}</code>" if command else "")
        + "</div>"
        f"<table><thead><tr><th>check</th><th>kind</th><th>status</th><th>summary</th><th>target</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>{''.join(sections)}"
        "<p class=\"meta\">A static pass reads metadata only and does not prove runtime correctness.</p>"
        f'<script type="application/json" id="results">{raw}</script>'
        "</main></body></html>\n")


def render_markdown(results: list[CheckResult]) -> str:
    """Short Markdown table (used for the GitHub Actions job summary)."""
    icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "skipped": "SKIP"}
    lines = ["| check | status | summary |", "|---|---|---|"]
    for r in results:
        summary = html.escape(r.summary, quote=False).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{r.check}` | **{icon.get(r.status, r.status)}** | {summary} |")
    findings = [f"- `{r.check}` {html.escape(x, quote=False)}" for r in results for x in r.evidence
                if x.startswith(("[fail]", "[warn]"))]
    if findings:
        lines += ["", "<details><summary>findings</summary>", "", *findings[:50], "", "</details>"]
    return "\n".join(lines) + "\n"


def render_markdown_report(results: list[CheckResult], command: str = "", version: str = "") -> str:
    """Standalone Markdown report: overall status, the summary table and every finding with its metrics."""
    overall = worst([r.status for r in results])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    head = [f"# thaki-model-doctor report: {overall.upper()}", "",
            f"{stamp} · version {version}" + (f" · `{command}`" if command else ""), ""]
    fence = "`" * 3
    details: list[str] = []
    for r in results:
        details += [f"## `{r.check}` ({r.kind}): {r.status.upper()}", "", html.escape(r.summary, quote=False), ""]
        details += [f"- {html.escape(x, quote=False)}" for x in r.evidence] or ["- no findings"]
        metrics = json.dumps(r.metrics, indent=2, ensure_ascii=False, default=str).replace(fence, "'''")
        details += ["", "<details><summary>metrics</summary>", "", fence + "json", metrics, fence, "",
                    "</details>", ""]
    return ("\n".join(head) + "\n" + render_markdown(results) + "\n" + "\n".join(details)
            + "\nA static pass reads metadata only and does not prove runtime correctness.\n")
