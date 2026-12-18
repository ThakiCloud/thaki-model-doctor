# Real Hugging Face Hub metadata fixtures

Metadata files fetched with `thaki-model-doctor inspect --remote <repo> --revision <sha> --save-dir ...`.
No weights are included. `tokenizer.json` is kept only for `all-MiniLM-L6-v2` (it carries the truncation setting the
tests check); it was dropped from the other directories to keep the repository small.

| Directory | Repository | Revision | License |
|---|---|---|---|
| `sentence-transformers__all-MiniLM-L6-v2` | sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 |
| `sentence-transformers__paraphrase-MiniLM-L3-v2` | sentence-transformers/paraphrase-MiniLM-L3-v2 | `4ca70771034acceecb2e72475f72050fcdde4ddc` | Apache-2.0 |
| `BAAI__bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT |
| `intfloat__e5-small-v2` | intfloat/e5-small-v2 | `ffb93f3bd4047442299a41ebb6fa998a38507c52` | MIT |
| `cross-encoder__ms-marco-TinyBERT-L2-v2` | cross-encoder/ms-marco-TinyBERT-L2-v2 | `81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc` | Apache-2.0 |
| `prajjwal1__bert-tiny` | prajjwal1/bert-tiny | `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837` | MIT |

The files are unchanged copies of the files in those repositories at those revisions, redistributed under the
licenses listed. `tests/test_hub_live.py` re-fetches the same revisions and checks that the results still match
(run with `TMD_HUB_TESTS=1`).
