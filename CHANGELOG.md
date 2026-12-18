# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-18

First public release.

### Added

- `inspect`: run every applicable static check on a local model directory.
- `inspect --remote <repo>`: inspect a Hugging Face Hub repository without downloading
  weights. Only an allowlist of small JSON files (config, tokenizer, sentence-transformers
  module configs) is fetched, pinned to the resolved commit. Weight sizes and parameter
  counts come from Hub metadata.
- `check-pooling`, `check-tokenizer` (with `--runtime` for a real tokenizer load and
  truncation probe), `check-buffers`, `check-lora`, `check-revision` (local or online,
  LFS sha256 and git blob sha1), `check-quant`, `check-onnx-parity`.
- `verify-onnx`: export a small PyTorch model to ONNX, compare outputs with ONNX Runtime
  on CPU, and benchmark latency (p50/p95) and peak RSS. Refuses pickle-only weights,
  remote code, and models above `--max-params`.
- Single-file HTML report (`--format html` or `-o report.html`): no external
  resources, no executable script, strict Content-Security-Policy.
- Composite GitHub Action (`action.yml`) with outputs, job summary, annotations, and
  report artifact upload.
- Exit codes: `0` pass, `1` failure (or warning with `--strict`), `2` usage/input error.

[0.1.0]: https://github.com/ThakiCloud/thaki-model-doctor/releases/tag/v0.1.0
