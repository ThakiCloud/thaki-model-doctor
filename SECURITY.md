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
- **No remote code by default.** Models that declare `auto_map` (custom modeling code) are skipped by the
  checks that load models. `--trust-remote-code` (for `doctor --with-weights` and `verify-onnx`) is the only way to
  enable it; it prints a warning on stderr and adds a warning to the result. Use it only for repositories you trust.
- **Bounded reads.** JSON files, safetensors headers (16 MB for remote reads) and GGUF metadata (8 MB) are read with
  size caps.
- **No weights unless asked.** Hub checks download the file listing and small JSON configs, and read safetensors and
  GGUF headers with HTTP `Range` requests. A server that ignores `Range` is an error, never a full download. Weights
  are downloaded only with `--with-weights`, into the Hugging Face cache, capped by `--max-download-mb`.
- **Network is controllable.** Only the Hugging Face Hub endpoint is contacted (`HF_ENDPOINT` if set).
  `--no-network`, `TMD_OFFLINE=1` or `HF_HUB_OFFLINE=1` disable it completely. Repository-provided paths are validated
  before files are written to a cache or `--save-dir`.
- **Tokens stay local.** `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`), if set, is sent only to the Hub endpoint, as an
  unredirected header so it is not forwarded to the CDN a download redirects to. Values of environment variables
  whose names look like secrets (`TOKEN`, `SECRET`, `PASSWORD`, `API_KEY`, `CREDENTIAL`, ...) and token-shaped strings (`hf_...`,
  `ghp_...`, `Bearer ...`) are redacted from every report and log line.
- **Reports are inert.** HTML reports contain no executable script (results are embedded as a
  non-executable `application/json` block) and set
  `Content-Security-Policy: default-src 'none'`; all model-provided strings are escaped.
- **GitHub Action.** Inputs are passed as environment variables, split with `shlex` and executed without a shell.
  The `hf-token` input is masked with `::add-mask::`. The action needs only `permissions: contents: read` and no
  secrets for public models, so it runs in pull requests from forks without `pull_request_target`.
