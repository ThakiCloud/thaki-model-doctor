"""Common result type for every check."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

PASS, WARN, FAIL, SKIPPED = "pass", "warn", "fail", "skipped"
STATIC, RUNTIME = "static", "runtime"
_ORDER = {SKIPPED: 0, PASS: 1, WARN: 2, FAIL: 3}


@dataclass
class CheckResult:
    """Outcome of one check.

    ``kind`` says whether the check only read metadata (``static``) or compared actual model outputs or tensors
    (``runtime``). A static pass never proves runtime correctness.
    """

    check: str
    kind: str
    status: str = PASS
    summary: str = ""
    evidence: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    target: str | None = None

    def worsen(self, status: str, line: str | None = None) -> None:
        """Raise the status to ``status`` if it is worse than the current one, and record why."""
        if _ORDER[status] > _ORDER[self.status]:
            self.status = status
        if line:
            self.evidence.append(f"[{status}] {line}")

    def note(self, line: str) -> None:
        self.evidence.append(line)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)


def skipped(check: str, kind: str, reason: str, target: str | None = None) -> CheckResult:
    return CheckResult(check=check, kind=kind, status=SKIPPED, summary=reason, evidence=[reason], target=target)


def worst(statuses: list[str]) -> str:
    return max(statuses, key=lambda s: _ORDER[s]) if statuses else SKIPPED
