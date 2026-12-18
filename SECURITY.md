# Security Policy

## Supported versions

Only the latest released version receives security fixes.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
**Security > Report a vulnerability** on this repository
(private vulnerability reporting). Do not open a public issue for security problems.

Include the version, the command you ran, and a minimal reproduction if possible.
We aim to acknowledge reports within five business days.

## Security model

thaki-model-doctor inspects files that may come from untrusted sources. It is designed so
that inspecting a model does not execute code from that model:

- **No pickle.** Static checks read JSON and safetensors headers only. `verify-onnx`
  refuses repositories that ship only pickle weights and loads with
  `use_safetensors=True`.
- **No remote code.** Models that declare `auto_map` (custom modeling code) are skipped,
  and `trust_remote_code` is always `False`.
- **Bounded reads.** JSON files and safetensors headers are read with size caps.
- **Network is opt-in.** Only `inspect --remote` and `check-revision --online REPO_ID` touch the
  network, and only the Hugging Face Hub endpoint (`HF_ENDPOINT` if set). Remote
  inspection downloads an allowlist of small JSON files and never downloads weights.
  Repository-provided paths are validated before files are written.
- **Tokens stay local.** `HF_TOKEN`, if set, is sent only to the Hub endpoint and is never
  written to reports.
- **Reports are inert.** HTML reports contain no executable script (results are embedded as a
  non-executable `application/json` block) and set
  `Content-Security-Policy: default-src 'none'`; all model-provided strings are escaped.
- **GitHub Action.** The command input is split with `shlex` and executed without a shell.
