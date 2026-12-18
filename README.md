# thaki-model-doctor

[![CI](https://github.com/ThakiCloud/thaki-model-doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/ThakiCloud/thaki-model-doctor/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Release checks for **Hugging Face models**: sentence embedders, cross-encoder rerankers, LLMs (including LoRA adapters
and GPTQ/AWQ/GGUF/NVFP4/FP8 quantized checkpoints) and Diffusers pipelines. It catches the compatibility defects that
let a model load without errors and then quietly produce different outputs than the one you evaluated, or fail only
once it is served: the wrong pooling, a different truncation length, a quantization config that contradicts the
tensors, a `max_model_len` the RoPE settings cannot reach, a pipeline component with no weights, an ONNX graph that
drifted, adapter keys that match nothing, the wrong revision on disk.

- A CLI (`thaki-model-doctor`), a small Python library, and a GitHub Action.
- JSON on stdout for machines, a single-file HTML report for people (`--format html` or `-o report.html`).
- The core needs only the Python standard library. Optional extras add numpy, tokenizers, or the PyTorch + ONNX
  Runtime stack. A check whose dependency is missing reports `skipped` and says why.
- Weights are never downloaded unless you pass `--with-weights`. Hub checks read the file listing, small JSON configs
  and the safetensors / GGUF headers through HTTP range requests (a few KB per file), and cache all of it. `--no-network`
  turns the network off completely. See [Network use and Hub download statistics](#network-use-and-hub-download-statistics).
- Model code is never executed unless you pass `--trust-remote-code` (which prints a warning).
- Inputs are treated as untrusted: no pickle is ever loaded, only safetensors headers are parsed (capped at 100 MiB,
  offsets checked against the file size), and file names from index files, `modules.json` or manifests cannot point
  outside the model directory.

## Install

There is no PyPI release. Install from GitHub, pinned to a tag:

```bash
pip install "git+https://github.com/ThakiCloud/thaki-model-doctor@v0.2.0"

# optional extras
pip install "thaki-model-doctor[numpy] @ git+https://github.com/ThakiCloud/thaki-model-doctor@v0.2.0"       # .npy/.npz inputs
pip install "thaki-model-doctor[tokenizers] @ git+https://github.com/ThakiCloud/thaki-model-doctor@v0.2.0"  # check-tokenizer --runtime
pip install "thaki-model-doctor[onnx] @ git+https://github.com/ThakiCloud/thaki-model-doctor@v0.2.0"        # verify-onnx
```

Wheels and sdists are also attached to each [GitHub Release](https://github.com/ThakiCloud/thaki-model-doctor/releases).
Python 3.10 to 3.13.

## 30-second tour

`doctor` runs every check that applies to a model, local or on the Hub:

```console
$ thaki-model-doctor doctor TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ --max-model-len 8192 --format markdown
```

It reads the configs and the safetensors header (by range request, 56 KB here), confirms that the packed GPTQ tensors
really are 4-bit with group size 128 as `quantization_config` says, and fails `check-serving`: the model has
`max_position_embeddings` 2048 and no RoPE scaling, so vLLM would refuse `--max-model-len 8192`.

Audit a Hub repository before you download it. Only the file listing and small JSON configs are fetched:

```console
$ thaki-model-doctor inspect --remote sentence-transformers/all-MiniLM-L6-v2 --eval-max-length 256 -o report.html
$ echo $?
1
```

The tokenizer check fails, and it is right to: this popular model declares **three different truncation lengths**.
sentence-transformers truncates at 256 (`sentence_bert_config.json`, the documented contract), `tokenizer_config.json`
says 512, and `tokenizer.json` itself truncates at 128. A runtime that loads `tokenizer.json` directly (ONNX pipelines,
Rust servers) embeds at most 128 tokens; one that trusts `tokenizer_config.json` uses up to 512.

```text
[fail] tokenizer_config.model_max_length = 512 but the model was evaluated at max_length 256; a runtime that reads tokenizer_config.json truncates differently
[fail] tokenizer.json.truncation.max_length = 128 but the model was evaluated at max_length 256; a runtime that reads tokenizer.json truncates differently
[warn] files disagree on the truncation length: [128, 256, 512]
```

Then check your own artifact before you ship it:

```bash
thaki-model-doctor check-pooling ./my-embedder --expected cls --expected-normalize true --expected-query-prefix "query: "
thaki-model-doctor check-tokenizer ./my-embedder --eval-max-length 256 --runtime
thaki-model-doctor verify-onnx ./my-embedder --max-p95-ms 50 -o report.html
```

Sample outputs from the first command: [JSON](examples/reports/all-MiniLM-L6-v2.inspect-remote.json),
[HTML](examples/reports/all-MiniLM-L6-v2.inspect-remote.html).

## Checks, and the incident each one prevents

Each check exists because the defect below happened to us while shipping embedding, reranker or LLM artifacts. The
test suite rebuilds every defect as a fixture and asserts `fail` on it and `pass` on the healthy version.

| Command | kind | Fails when | The incident behind it |
|---|---|---|---|
| `doctor` | both | any check below fails. `--checks auto` (default) picks the checks that apply from the files present; `--checks` takes a comma list of `inspect`, `tokenizer`, `pooling`, `quant`, `serving` (alias `vllm`), `diffusers`, `onnx`, `revision`, or `all` | One command for CI and for the GitHub Action. Hub repos are checked from metadata; `--with-weights` adds the checks that need weights. |
| `check-pooling` | static | the pooling or normalisation that sentence-transformers will actually use differs from `--expected*` (a missing query prompt is a warn); also the `1_Pooling` config is missing or enables no mode, its `word_embedding_dimension` differs from `hidden_size` with no `Dense` in between, or `Normalize` runs before `Pooling` | A CLS-trained embedder shipped without `modules.json`. A plain `SentenceTransformer(repo)` load mean-pooled it, did not normalise, and added no query prefix. |
| `check-tokenizer` | static | a declared truncation length differs from `--eval-max-length`, `model_max_length` > `max_position_embeddings` (+1/+2 padding offsets allowed), or a token id in `tokenizer.json` is ≥ `vocab_size` (an embedding lookup out of range) | `tokenizer_config.json` said 512, the model was evaluated at 256, and a downstream runtime had no length argument, so it truncated differently. |
| `check-tokenizer --runtime` | runtime | `tokenizer.json`, encoded by the `tokenizers` library exactly as stored, truncates to a different length than evaluated, or beyond the position table | Same incident, seen from the runtime side: what ONNX and Rust pipelines really do. Works with `tokenizers` < 1.0 and >= 1.0 (1.0 replaced `enable_truncation` with a builder + `compile()`). |
| `check-buffers` | runtime | `position_ids` ≠ arange, NaN/Inf, `inv_freq` not equal to `1/base^(2i/dim)` (base/dim read from the module or its config), cos/sin cache wrong at position 0 | With meta-device loading, a remote-code encoder's `persistent=False` buffers were never filled. The first symptom was an `IndexError`; patching around it would have left garbage rotary tables and silently wrong embeddings. |
| `check-onnx-parity` | runtime | two output files disagree: min cosine < gate (embedder) or max abs logit diff > gate (reranker), shape mismatch, NaN/Inf | An exported graph must reproduce the framework outputs. We gate embedders on cosine ≥ 0.999 and rerankers on logit diff ≤ 0.05. |
| `verify-onnx` | runtime | loads the model in PyTorch, exports (or loads) ONNX, runs the same batch through ONNX Runtime **at two sequence lengths**, applies the parity gate; also benchmarks CPU latency and peak RSS, with optional `--max-p95-ms` / `--max-rss-mb` gates | Same incident, without hand-written dump scripts. The second sequence length catches traced graphs that baked the export shape in as a constant. |
| `check-lora` | static | adapter modules matching base parameters < `--min-match` (default 100%), or incompatible LoRA shapes; prints a likely prefix rewrite | Loaders match adapter tensors by name. When the prefixes differed, the adapter was silently dropped and responses were byte-identical to the base model. |
| `check-revision` | static | local commit ≠ expected, files from mixed commits, hash mismatch, pinned file missing. `--online` verifies local files against the Hub listing (LFS sha256 for weights, git blob id for small files) | The weights on disk were not the revision a registry pinned, so the "official" configuration measured different weights. |
| `check-quant MODEL` | static | `quantization_config` (or `quantize_config.json`, `quant_config.json`, ModelOpt `hf_quant_config.json`) disagrees with itself across files, or with the tensors: GPTQ/AWQ packed shapes imply other `bits`/`group_size`; compressed-tensors NVFP4 lacks `weight_packed`/`weight_scale` or uses another group; FP8 block scales have the wrong shape; a pre-quantized method on dense weights; quantized tensors with no config. GGUF: the quant tag in the file name contradicts `general.file_type`, or `context_length` contradicts `config.json`. Missing `torch_dtype` is a warn | A checkpoint labelled 4-bit/g128 whose tensors were packed with group 64 loads in some kernels and returns garbage in others. A file named `Q4_K_M` that was actually `Q8_0`. |
| `check-serving` | static | `--max-model-len` exceeds what vLLM derives from the config (the smallest length key times the RoPE factor, by vLLM's rules per `rope_type`); `rope_scaling` names two different types, lacks `factor`, or lacks the keys `llama3`/`longrope` need. Warns on yarn without `original_max_position_embeddings`, no `generation_config.json` for a causal LM, disjoint `eos_token_id`, missing `architectures`/dtype | A server started with a context length the model was never configured for: vLLM refused to start, or with an override, generated garbage past the trained length. |
| `check-diffusers` | static | a component in `model_index.json` has no folder, no `config.json` / `scheduler_config.json`, no weights, a tokenizer without vocabulary, or an index that names a missing shard; a LoRA repo has no LoRA keys. Pickle-only components are a warn | A pipeline pushed without its `vae/` weights loads the text encoder and dies at the first `__call__`. |
| `check-onnx` (in `doctor`) | static | the configs under `onnx/` contradict the root configs (architecture, sizes, vocab), or a >2 GiB `.onnx` file has no external data. A different `tokenizer.json` is a warn. With `--with-weights` it runs `verify-onnx` | An ONNX export left over from an older revision of the model. |
| `check-revision` (in `doctor`, Hub) | static | the small files at the resolved commit do not match the git blob ids the Hub lists. Warns when the revision is a branch instead of a commit, or a weight file has no sha256 | Reproducible CI needs a pinned commit, and the configs actually read must be the ones at that commit. |
| `check-quant REF QUANT` | runtime | worst-group Spearman of quantised vs reference scores < `--fail-below` (warn below `--min-spearman`) | A dynamic INT8 reranker kept running but scrambled its rankings: Spearman about 0.3 against the reference. |
| `inspect` | static | safetensors header malformed or oversized, offsets outside the file, a shard from the index missing, a name escaping the directory | Header-only summary of params, dtypes and shards. Pickle files are flagged, never loaded. |
| `inspect --remote` | static | the repository or its configs cannot be read; warns on pickle-only weights and remote code; then runs `check-pooling` and `check-tokenizer` on the fetched configs | Pre-download audit: catch the contract problems above before pulling gigabytes, using only JSON metadata and the Hub's own parameter counts. |

`kind` is `static` (only configs and headers were read) or `runtime` (actual outputs or tensors were compared).
**A static pass does not prove runtime correctness.**

## Validation on real public models

Everything in this table was measured, on the pinned revisions shown, and is pinned by tests
(`tests/test_hub_fixtures.py` offline on frozen metadata, `tests/test_hub_live.py` against the Hub with
`TMD_HUB_TESTS=1`, run in CI). Only models with at most 17.4M parameters were loaded.

| Model (revision) | Command | Result | Finding |
|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 (`1110a24`) | `inspect --remote … --eval-max-length 256` | **fail** | Three truncation lengths: 256 (sentence-transformers), 512 (`tokenizer_config.json`), 128 (`tokenizer.json`). Pooling contract (mean + normalize) passes. |
| same | `check-tokenizer --runtime --eval-max-length 256` | **fail** | `tokenizer.json` really truncates a long input to 128 tokens, with tokenizers 0.23.3 and 1.0.0 alike. |
| sentence-transformers/paraphrase-MiniLM-L3-v2 (`4ca7077`) | `inspect --remote … --eval-max-length 128` | **fail** | `max_seq_length` 128 vs `model_max_length` 512. |
| BAAI/bge-small-en-v1.5 (`5c38ec7`) | `inspect --remote … --expected-pooling cls --expected-normalize true --eval-max-length 512` | pass | CLS + normalize declared, lengths consistent. With `modules.json` removed (our incident), `check-pooling` fails: mean pooling, no normalisation. |
| intfloat/e5-small-v2 (`ffb93f3`) | `inspect --remote … --expected-query-prefix "query: "` | warn | The model expects a `query: ` prefix but declares no prompts; every caller must add it by hand. |
| prajjwal1/bert-tiny (`6f75de8`) | `inspect --remote …` | warn | Pickle-only weights (`pytorch_model.bin`), no `model_max_length`, no sentence-transformers config. |
| cross-encoder/ms-marco-TinyBERT-L2-v2 (`15192f1` on disk, `81d1926` pinned) | `check-revision --expected-revision 81d1926 --online …` | **fail** | Local revision differs and `config.json` does not match the pinned git blob (that commit's config change was later reverted); the weights match. On `81d1926` the same check passes with 2 files verified. |
| hf-internal-testing/tiny-random-LlamaForCausalLM (`9fb1912`) | `check_buffers_module(model)` | pass → **fail** | Loaded normally, `inv_freq` equals `1/10000^(2i/4)`. Overwritten with garbage (what a loader that skips non-persistent buffers can leave), the check fails. |
| cross-encoder/ms-marco-TinyBERT-L2-v2 (`81d1926`) | `verify-onnx --mode reranker` | pass | Max abs logit diff 8.6e-06 over 12 scores (2 sequence lengths). |
| sentence-transformers/paraphrase-MiniLM-L3-v2 (`4ca7077`) | `verify-onnx` | pass | Min cosine 0.9999999999998 over 16 rows (sequence lengths 128 and 64). |

v0.2 checks, metadata only (configs plus header range requests, no weights downloaded), measured on 2026-12-18 at the
`main` revision of each repository:

| Model | Command | Result | Finding |
|---|---|---|---|
| TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ | `doctor … --checks quant` | pass | Packed shapes imply 4 bits, group 128, as declared. |
| TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ | `doctor … --checks quant` | pass | Same, AWQ layout; 56 KB of safetensors header read. |
| TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF | `doctor … --checks quant` | pass | 12 GGUF files: every file-name tag matches `general.file_type`. |
| TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ | `doctor … --checks serving --max-model-len 8192` | **fail** | vLLM derives at most 2048 (no RoPE scaling). |
| unsloth/Llama-3.2-1B-Instruct | `doctor … --checks serving` | pass | `llama3` RoPE scaling complete; derived max length 131072. |
| nvidia/Llama-3.1-8B-Instruct-FP4 | `doctor … --checks quant` | pass | ModelOpt NVFP4 (`hf_quant_config.json` and `quantization_config` agree, group 16). |
| RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic | `doctor … --checks quant` | pass | compressed-tensors FP8. |
| hf-internal-testing/tiny-stable-diffusion-pipe | `doctor … --checks diffusers` | warn | Every component present; some ship pickle weights only. |

`verify-onnx` also prints CPU latency (p50/p95/mean for PyTorch and ONNX Runtime) and peak RSS. Those numbers depend
on the machine and its load, so they are not listed here as results.

## Output

Every command prints one JSON object (or a list, when several results apply):

```json
{
  "check": "check-pooling",
  "kind": "static",
  "status": "fail",
  "summary": "default load: pooling=mean, normalize=False, prompts=[]",
  "evidence": [
    "[warn] modules.json is missing: sentence-transformers falls back to mean pooling, no normalisation",
    "[fail] default load pools with 'mean' but the model contract is 'cls'",
    "[fail] default load normalize=False, contract normalize=True"
  ],
  "metrics": {"detected": {"pooling": "mean", "normalize": false, "prompts": {}, "source": "..."}, "expected": {"...": "..."}},
  "target": "./my-embedder"
}
```

- `status` is `pass`, `warn`, `fail` or `skipped`.
- `--format html` or `--format markdown` prints a standalone report instead. `-o FILE` (repeatable) also writes the
  report to a file: `.html` gives HTML, `.md` Markdown, anything else JSON. The HTML has no scripts, fonts, images or network requests (a strict
  Content-Security-Policy is set), all values are escaped, and the raw JSON is embedded as an inert data block.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | every result is `pass`, `warn` or `skipped` |
| `1` | at least one `fail`, or a `warn` when `--fail-on warn` (or `--strict`) is given |
| `2` | usage error or unreadable input (also an unknown subcommand, check name or flag) |

`--fail-on`, `--strict`, `--format`, `-o` and `--no-network` work before or after the subcommand.

## Commands

```bash
# Every applicable check, local directory or Hub repo (metadata only)
thaki-model-doctor doctor ./my-model
thaki-model-doctor doctor org/model --revision <sha> --checks quant,serving --max-model-len 32768 -o report.md
thaki-model-doctor doctor org/embedder --revision <sha> --expected-pooling cls --expected-normalize true --eval-max-length 512
thaki-model-doctor doctor org/model --revision <sha> --with-weights --checks onnx,revision   # downloads weights (HF cache)

# Static quantization config check, vLLM serving config, Diffusers pipeline (local directories)
thaki-model-doctor check-quant ./my-gptq-model
thaki-model-doctor check-serving ./my-llm --max-model-len 32768
thaki-model-doctor check-diffusers ./my-pipeline

# Header-only summary: params, dtypes, shards, config. Pickle files are flagged but never loaded.
thaki-model-doctor inspect ./my-model

# Pre-download audit of a Hub repo (metadata JSON only; HF_TOKEN is used for gated repos, HF_ENDPOINT is honoured)
thaki-model-doctor inspect --remote BAAI/bge-small-en-v1.5 --revision <sha> --expected-pooling cls --eval-max-length 512 --save-dir ./audit

# Pooling / normalisation / prompt contract
thaki-model-doctor check-pooling ./my-embedder --expected cls --expected-normalize true --expected-query-prefix "query: "

# Every declared truncation length vs the evaluated length; --runtime also encodes with tokenizer.json
thaki-model-doctor check-tokenizer ./my-embedder --eval-max-length 256 --runtime

# Non-persistent buffers: static hint from the config, and a runtime check on buffers dumped from a loaded model
thaki-model-doctor check-buffers --model-dir ./my-encoder
thaki-model-doctor check-buffers --npz buffers.npz --rope-base 10000 --rope-dim 64

# PyTorch vs ONNX Runtime, end to end (exports unless --onnx is given), with latency and memory gates
thaki-model-doctor verify-onnx ./my-embedder --max-length 256 --threads 2 --max-p95-ms 50 --save-onnx model.onnx
thaki-model-doctor verify-onnx ./my-reranker --mode reranker --inputs pairs.tsv --onnx exported/model.onnx

# Compare two output files you produced yourself
thaki-model-doctor check-onnx-parity torch_vecs.npy onnx_vecs.npy --mode embedder --min-cos 0.999
thaki-model-doctor check-onnx-parity torch_logits.json onnx_logits.json --mode reranker --max-logit-diff 0.05

# Adapter keys and shapes vs the base model
thaki-model-doctor check-lora ./my-adapter ./base-model

# Pinned revision and hashes vs disk (HF cache snapshots and local_dir download metadata are understood)
thaki-model-doctor check-revision ./model --expected-revision 1a2b3c4d
thaki-model-doctor check-revision ./model --manifest manifest.json
thaki-model-doctor check-revision ./model --expected-revision <sha> --online org/model

# Rank fidelity of quantised scores, worst group gates
thaki-model-doctor check-quant fp32_scores.json int8_scores.json --min-spearman 0.98 --fail-below 0.95
```

`verify-onnx` refuses to load pickle-format checkpoints (safetensors only), skips remote-code models unless
`--trust-remote-code` is given (it then prints a warning and adds one to the result), and refuses models larger than `--max-params` (default 1e9, counted from the
safetensors headers before anything is loaded). Embedders are compared after pooling (from `modules.json`, or
`--pooling`); rerankers on logits. Peak RSS is cumulative for the process, so the ONNX figure includes the PyTorch
model loaded before it.

Input formats:

- Vector and score files: `.json` (a list, a list of rows, or `{"vectors"|"embeddings"|"scores"|"logits": ...}`),
  `.jsonl`, `.csv`, `.tsv`, or `.npy` (read with `allow_pickle=False`).
- `check-quant` also accepts a JSON object `{group_id: [scores, ...]}`, for example one query's candidates per group.
- A revision manifest looks like `{"revision": "<commit>", "files": {"model.safetensors": "<sha256>"}}`. Values may
  also be prefixed `sha256:` or `git-sha1:` (git blob id).
- `verify-onnx --inputs`: one text per line, or `query<TAB>document` per line for `--mode reranker`.

## GitHub Actions

The repository is a composite action. It installs the tool at the action's own version, runs `doctor` on one model,
writes `report.json`, `report.md` and `report.html`, uploads them as an artifact, adds the Markdown table to the job
summary, emits one annotation per failed or warned check, and fails the step with the CLI's exit code.

```yaml
name: model-doctor
on:
  pull_request:
  workflow_dispatch:

permissions:
  contents: read            # the action needs nothing else

jobs:
  doctor:
    runs-on: ubuntu-latest
    steps:
      - uses: ThakiCloud/thaki-model-doctor@v0.2.0
        id: doctor
        with:
          model: BAAI/bge-small-en-v1.5                        # Hub repo id, or a path after actions/checkout
          revision: 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a   # pin a commit; a branch gives a warning
          checks: pooling,tokenizer,revision                   # or auto (default) / all
          args: --expected-pooling cls --expected-normalize true --eval-max-length 512
          fail-on: fail                                        # or warn
          format: markdown                                     # json | markdown | html for the `report` output
      - if: always()
        run: echo "status=${{ steps.doctor.outputs.status }} report=${{ steps.doctor.outputs.report }}"
```

| Input | Default | Meaning |
|---|---|---|
| `model` | | Hub repo id (`org/name`) or a workspace path |
| `revision` | `main` | branch, tag or commit sha |
| `checks` | `auto` | comma list of `inspect`, `tokenizer`, `pooling`, `quant`, `serving` (`vllm`), `diffusers`, `onnx`, `revision`, or `auto` / `all` |
| `fail-on` | `fail` | `fail`: only failures fail the step; `warn`: warnings do too |
| `format` | `markdown` | which report the `report` output points to (all three are written) |
| `args` | | extra CLI options, split with shell rules and never run through a shell |
| `max-model-len` | | the `--max-model-len` you will serve with (serving check) |
| `with-weights` | `false` | allow checks that download weights |
| `no-network` | `false` | use cached metadata only |
| `hf-token` | | token for gated or private models; leave empty for public ones |
| `cache` | `true` | keep Hub metadata in `actions/cache` between runs |
| `extras`, `python-version`, `report-dir`, `upload-artifact`, `artifact-name`, `fail-on-error` | | as in v0.1 |
| `command`, `strict` | | the v0.1 interface (a full command line), still supported |

Outputs: `status` (`pass`, `warn`, `fail`, `skipped`, or `error` for a usage error), `exit-code`, `report`, `json`,
`markdown`, `html`.

**Pull requests from forks.** The action needs no secrets and no write permission. For public models leave `hf-token`
empty: it works the same in fork PRs, where secrets are empty, under `permissions: contents: read`, and with the plain
`pull_request` trigger. Do not switch to `pull_request_target` to get secrets into a fork PR; that runs untrusted code
with your repository's token. For gated or private models, pass `hf-token: ${{ secrets.HF_TOKEN }}` in workflows that
only run on trusted branches. The token is masked in the log (`::add-mask::`), sent only to the Hub endpoint (never to
the CDN a download redirects to), and redacted from every report.

A complete workflow with static, pre-download and ONNX jobs is in
[`examples/github-actions/model-doctor.yml`](examples/github-actions/model-doctor.yml). This repository's own CI runs
the action on passing and failing fixtures. The Marketplace listing status is in [docs/MARKETPLACE.md](docs/MARKETPLACE.md).

### Live demo

[ThakiCloud/thaki-model-doctor-action-demo](https://github.com/ThakiCloud/thaki-model-doctor-action-demo) runs the
action from `@v0.2.0` on GitHub-hosted runners against two public models:

a healthy embedder that must pass and a defective one (no `modules.json`) that must fail.

| Workflow | Model | Run (GitHub-hosted runner, 2026-12-18) | Result | What the action reported |
|---|---|---|---|---|
| healthy-model | BAAI/bge-small-en-v1.5 (`5c38ec7`) | [run 50285375260](https://github.com/ThakiCloud/thaki-model-doctor-action-demo/actions/runs/50285375260) | **pass** (`status=pass`, `exit-code=0`) | pooling cls + normalize as declared, lengths consistent at 512, 8 metadata files match their git blob ids |
| defective-model | prajjwal1/bert-tiny (`6f75de8`) | [run 50285375269](https://github.com/ThakiCloud/thaki-model-doctor-action-demo/actions/runs/50285375269) | **fail** (`status=fail`, `exit-code=1`, step red as intended) | `check-pooling` fail: no `modules.json`, default load is mean pooling without normalisation; `check-tokenizer` warn: no `model_max_length` |

## Network use and Hub download statistics

Hugging Face counts downloads from requests for certain files. A CI tool that downloads models on every pull request
inflates those numbers for the model authors and costs the Hub bandwidth. thaki-model-doctor keeps its footprint small:

- **No weights by default.** Without `--with-weights` no weight file is ever requested in full. Safetensors and GGUF
  metadata is read with HTTP `Range` requests (the 8-byte length plus the JSON header; the GGUF key-value block up to
  8 MB, normally a few hundred KB); a server that ignores `Range` is an error, never a fallback to a full download.
- **Minimal requests.** One API call for the file listing, then only the small configs the selected checks need. When
  explicit `--checks` do not need `tokenizer.json`, it is not fetched.
- **Cache first.** Files are read from the Hugging Face cache (`HF_HUB_CACHE`) when present, then from this tool's
  cache (`~/.cache/thaki-model-doctor`, `TMD_CACHE_DIR`, `off` disables it). Answers for a commit sha are immutable,
  so a pinned revision costs zero requests on the second run. The action keeps that cache in `actions/cache`.
- **Offline mode.** `--no-network` (or `TMD_OFFLINE=1`, or `HF_HUB_OFFLINE=1`) answers only from the caches and fails
  cleanly when something is missing.
- **Identified.** Requests carry `User-Agent: thaki-model-doctor/<version> (+https://github.com/ThakiCloud/thaki-model-doctor)`,
  plus `ci/github-actions` in Actions, so the traffic is attributable. `--with-weights` uses `huggingface_hub` with the
  same identification and the HF cache, and refuses downloads above `--max-download-mb` (default 2048).

## Library

```python
from thaki_model_doctor import check_pooling, check_buffers_module, dump_nonpersistent_buffers, inspect_remote, run_doctor

for r in run_doctor("TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ", checks=["quant", "serving"], max_model_len=4096):
    print(r.check, r.status, r.summary)

print(check_pooling("./my-embedder", expected_pooling="cls").to_json())

for r in inspect_remote("BAAI/bge-small-en-v1.5", eval_max_length=512):
    print(r.check, r.status, r.summary)

model = load_my_model()                   # however you load it in production
print(check_buffers_module(model).status) # runtime check, no file round-trip
dump_nonpersistent_buffers(model, "buffers.npz")  # or dump them for the CLI / CI
```

`verify_onnx`, `render_html`, `check_quant_config`, `check_serving`, `check_diffusers`, `local_view` and `remote_view`
are importable the same way.

## Limitations

- **A static pass does not prove runtime correctness.** Static checks read metadata only. Use the runtime checks on
  real outputs before you release.
- Runtime comparisons are only as good as the inputs: use the same texts, order and preprocessing on both sides.
  `verify-onnx` ships a small default input set (mixed lengths, non-ASCII, an over-long text); pass `--inputs` with
  your own traffic for a release gate.
- `verify-onnx` exports with the TorchScript exporter when available and falls back to the dynamo exporter. Models
  that neither can export are reported as `fail` with both errors.
- `check-buffers` knows the common buffer names (`position_ids`, `inv_freq`, `original_inv_freq`, `cos_cached`,
  `sin_cached`). Custom names get only the NaN/Inf and magnitude checks. Scaled RoPE variants are checked for
  shape and monotonicity, not against the closed form.
- `check-lora` matches PEFT-style names. It reads no tensor bodies, so an adapter that matches by name but was never
  trained (`lora_B` all zeros) is not detected.
- `check-pooling` models sentence-transformers' loading rules. Other runtimes have their own defaults.
- The default gates (cosine 0.999, logit 0.05, Spearman 0.98/0.95) are the ones we use, not universal truths.
- `check-serving` mirrors vLLM's rules for deriving the maximum model length from `config.json`; other servers (TGI,
  SGLang, llama.cpp) differ in details. It reads configs only and does not start a server.
- `check-quant MODEL` checks consistency between declarations and tensor shapes and dtypes. It cannot tell whether
  the quantized values are good; use `check-quant REF QUANT` on real scores for that.
- Hub checks read at most 64 safetensors shard headers and 32 GGUF files per repository.

## Development

```bash
pip install -e ".[dev,tokenizers]"
pytest -q                          # offline suite
TMD_HUB_TESTS=1 pytest tests/test_hub_live.py   # live Hub checks (downloads small models)
ruff check .
```

See [CHANGELOG.md](CHANGELOG.md) and [SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE). The metadata files under `tests/fixtures/hub` are unmodified copies from the
listed public repositories, redistributed under their licenses (see that directory's README).
