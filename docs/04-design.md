# 4. What was built and why it has this shape

```
 caller ── POST /v1/systemone ──▶ service/judge_service.py
                                   │  1. the publisher's adapter file builds the prompt (token ids, label ids)
                                   │  2. a scheduler thread packs queued questions into one pass
                                   │  3. libloom_text_embed: rows_prefill → row_logits  (GPU, Loom package)
                                   │  4. log-softmax of the label logits; the adapter's own code builds the answer
 caller ◀── answers per question ──┘
```

Three layers carry our changes. Each is a branch of a fork of somebody else's repository, and each can be read as one `git diff` against the pinned base (exact commits are in [../build/versions.md](../build/versions.md)).

## Layer 1: the package generator (`loom-skills`, 13 commits, 6 files, +232/−8)

| Change | What it does |
|---|---|
| Non-causal request mask | A GGUF with `attention.causal = false` marks the package `non_causal`. `g_token_vis` writes, for each token, the last position of its run; `flash2` and the split-dims kernel mask keys beyond it; consumers that cannot carry the mask (speculative drafting) are refused at generation time. The mask is read from the model, so a package knows by itself that it is bidirectional. |
| No split-K scratch in prefill epochs of such a package | `%pacc` and `%pml` shrink from epoch × 1 MiB to 256 bytes; the scratch of one pass drops from 3.67 to 2.16 GiB. Safe only when the host feeds whole runs of at least 64 tokens, which the library below guarantees. |
| Fused tensors of newer llama.cpp converters | `attn_qkv_gate` and `ssm_beta_alpha` are recognised; `ssm_beta_alpha` is split into F32 `ssm_beta` and `ssm_alpha` at load time; `g_split_qkv_gate` is emitted without hyper-connections. |
| BF16 head | `@g_bf16_values` is defined whenever the checkpoint has a BF16 tensor. |

The last two are independent of the mask and useful to anyone building a package from such a GGUF; the first two belong together.

## Layer 2: the host library (`libloom_text_embed`, 15 commits over the upstream subtree)

| Change | What it does |
|---|---|
| Port to Loom SDK 0.3.0 | No epoch-shape catalogue; transfer regions; snapshot blocks as a sequence; no forced `preload` parameter mode at a low locked-memory limit. |
| Refusals | A non-causal prompt that is not one whole epoch of at least 64 tokens is refused rather than attended causally; any prefill on a started row is refused. Without them a split question would be answered with the wrong mask and no error. |
| `rows_prefill` | Whole prompts of several rows in one epoch. |
| Memory | `loom_text_embed_memory` (pool counters), `loom_text_embed_trim_idle` (return idle working area), and in `row_begin` a wait and retry of a deferred reservation, up to about 5 seconds. |

## Layer 3: the service (`service/judge_service.py`)

About 500 lines of Python, standard library plus NumPy and the publisher's own dependencies, `ctypes` to the library, `http.server` for HTTP. Its shape follows from the decisions below.

**The publisher's code builds the prompt and the answer; the service replaces only the engine call.** The adapter file is loaded as a module by path, unchanged, and its `_plan` (prompt rendering, token ids, label ids) and `_answer` (probabilities, confidence, refusal of incomplete label sets) run exactly as in the publisher's own setup. In between, instead of an HTTP call to an engine, the service reads a pass. This keeps the contract with the caller the publisher's, and it made verification simple: the adapter in front of the service and the service alone answer byte for byte alike (chapter 5). It also means the adapter's file is not copied into this repository; it is fetched at setup and checked by hash.

**One scheduler thread owns the package.** The library wants calls on a handle serialised. Requests are queued; as soon as the GPU is free the scheduler takes questions from the head, in arrival order, while rows and the epoch's token capacity last. A question that does not fit opens the next pass first, so a long one does not starve behind short ones. A pass never waits for more questions to arrive: what is there goes, and a single question goes alone. This choice is deliberate: waiting for a full pass would add delay to the common single question, and packing gains little throughput anyway (chapter 3).

**Refuse, never cut.** A question longer than the epoch (6144 tokens in our package) is answered with HTTP 413, and one shorter than 64 tokens with 400. The mask needs the whole question in one pass, and the library needs at least 64 tokens to take the whole-run path. A silent cut or a silent causal fallback would return a believable wrong answer.

**Stuck GPU is visible.** `GET /health` reports `stalled` with HTTP 503 when a pass has run longer than a minute (passes take seconds) or when the scheduler thread is gone. A request that waits more than two minutes gets an error of its own instead of hanging.

**Request hygiene at the door.** The body is read with a size limit and a timeout; a token id outside the vocabulary, a non-number length, a body that stops half way, a `NaN` in a logits row each end in a defined status (400, 408, 413, 502) and not in a dropped connection or a crash.

**llama-server shape for comparison.** The same process answers `GET /v1/models` and `POST /completion` with token-id prompts and `n_probs`, the way llama-server does, because that is the form the publisher's adapter uses for its `llama` backend and the form [`lab/compare.py`](../lab/compare.py) reads. `--alias` sets the model name; the adapter checks it against what the caller asks for and answers 422 on a mismatch.

## The package shape

Built from the Q4_K_M GGUF: context 6144, prefill epoch 6144, pool 8192 positions, 4 rows. The epoch is 6144 because the longest question in our set was 5973 tokens, and the mask forbids splitting. The pool is 8192 for the whole package at any number of rows because only one epoch is in the cache at a time and a row is released after its answer. Four rows, the number the packing experiment in chapter 3 was run with; more rows were not tried.

## What is deliberately not here

- **Image input.** The model is multimodal; the Loom package is text only.
- **Decoding.** The model answers with one token and the service reads one logits row. There is no generation.
- **A second kernel test suite.** The kernel tests of the starter kit against NumPy were not run on this package; the comparison with a reference engine covers the whole path instead (chapter 8).
