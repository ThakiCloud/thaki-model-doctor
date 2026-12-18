"""Keep secrets out of everything this tool prints or writes.

Every report (stdout, ``-o`` files, the GitHub job summary, annotations, error messages) goes through
:func:`redact`. It removes the values of token-like environment variables and anything shaped like a Hugging Face
or GitHub token, so a token that ends up in an exception message or a model config value never reaches a log.
"""

from __future__ import annotations

import os
import re
import sys

_SECRET_VAR = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL)", re.IGNORECASE)
_SECRET_SHAPES = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,})")
MASK = "***"


def _secret_values() -> list[str]:
    vals = []
    for k, v in os.environ.items():
        if _SECRET_VAR.search(k) and v and len(v) >= 8:
            vals.append(v)
    return sorted(set(vals), key=len, reverse=True)


def redact(text: str) -> str:
    for v in _secret_values():
        text = text.replace(v, MASK)
    return _SECRET_SHAPES.sub(MASK, text)


TRUST_REMOTE_CODE_WARNING = (
    "WARNING: --trust-remote-code executes Python code from the model repository with your permissions. Only use it "
    "on repositories you have reviewed, pinned to a commit, and never with secrets in the environment.")


def warn_trust_remote_code() -> None:
    print(TRUST_REMOTE_CODE_WARNING, file=sys.stderr)
