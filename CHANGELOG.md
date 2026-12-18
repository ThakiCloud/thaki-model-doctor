# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-18

### Added

- `doctor TARGET`: one command for a local directory or a Hub repo id. `--checks auto` (default) picks the checks
  that apply; `--checks` takes `inspect,tokenizer,pooling,quant,serving,diffusers,onnx,revision` (`vllm` is an alias
  of `serving`) or `all`.
- `check-quant MODEL` (one path): static quantization check. Reads `quantization_config`, `quantize_config.json`,
  `quant_config.json` and ModelOpt `hf_quant_config.json`, and compares them with each other and with the tensor
  dtypes and shapes: GPTQ/AWQ packed shapes (implied bits and group size), compressed-tensors (NVFP4, FP8, int),
  FP8 block scales, bitsandbytes, GGUF (`general.file_type` vs the tag in the file name, `context_length` vs
  `config.json`). Missing `torch_dtype` is a warning. Two paths still run the rank-correlation check.
- `check-serving`: vLLM static check. Derives the maximum model length the way vLLM does (length keys, RoPE factor per
  `rope_type`), fails `--max-model-len` above it, validates `rope_scaling`, and warns about `generation_config.json`
  and `eos_token_id` problems.
- `check-diffusers`: `model_index.json` components, scheduler config, tokenizer vocabulary, weights, sharded indexes,
  LoRA repositories.
- `check-pooling`: the `1_Pooling` config must exist and enable a mode, `word_embedding_dimension` must equal
  `hidden_size` unless a `Dense` module follows, and `Normalize` must come after `Pooling`.
- `check-tokenizer`: token ids in `tokenizer.json` must be below `vocab_size`.
- `doctor` on the Hub: ONNX config consistency (`onnx/` vs root configs, >2 GiB without external data) and revision
  checks (pinned commit, git blob ids of the configs read, sha256 available for weights).
- Safetensors and GGUF metadata of Hub repos are read with HTTP range requests; weights are never downloaded unless
  `--with-weights` is given (then via `huggingface_hub` into the HF cache, capped by `--max-download-mb`).
- Caching: the HF cache is read first, then `~/.cache/thaki-model-doctor` (`TMD_CACHE_DIR`). A pinned commit needs no
  requests on the second run.
- `--no-network` (also `TMD_OFFLINE=1` / `HF_HUB_OFFLINE=1`).
- `--fail-on fail|warn` (`--strict` remains as an alias for `warn`), `--format markdown` and `-o report.md`.
- `--trust-remote-code` for `doctor --with-weights` and `verify-onnx`, off by default, with a warning on stderr and in
  the result.
- User-Agent `thaki-model-doctor/<version>` on every request (`ci/github-actions` added inside Actions).
- GitHub Action: `model`, `revision`, `checks`, `fail-on`, `format`, `args`, `max-model-len`, `with-weights`,
  `no-network`, `hf-token` and `cache` inputs; `report` and `markdown` outputs; Markdown job summary. The v0.1
  `command` and `strict` inputs keep working.
- `docs/MARKETPLACE.md`: Marketplace requirements and the steps that need a person.

### Security

- Tokens and other secrets are redacted from every report, log line and job summary. The Hub token is sent as an
  unredirected header, so it never reaches the CDN a download redirects to, and only to the Hub endpoint.

### Changed

- The scope now includes quantized LLMs, serving configs and Diffusers pipelines.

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

[0.2.0]: https://github.com/ThakiCloud/thaki-model-doctor/releases/tag/v0.2.0
[0.1.0]: https://github.com/ThakiCloud/thaki-model-doctor/releases/tag/v0.1.0
