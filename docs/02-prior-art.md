# 2. What existed

This chapter lists what we found before writing code, and what each piece gave and did not give. Where a fact comes from a source we read rather than something we ran, the source is named.

## The model

T-Decision-1 is a family of decision models (0.8B, 2B, 4B, 9B, 27B; Apache-2.0 per the model cards; Russian and English) published by T-Tech. The 9B model is a fine-tune of `Qwen/Qwen3.5-9B` with all parameters trained, including the output head. Its architecture is the Qwen3.5 hybrid: 32 layers, of which 8 are full-attention layers and 24 are Gated DeltaNet (a linear-attention recurrence); hidden size 4096, 16 attention heads over 4 key-value heads, head size 256.

What the publisher gives for serving:

- `tdecision_adapter.py`, which implements the `POST /v1/systemone` format and talks to an engine through one of three backends: SGLang, vLLM or llama.cpp. For llama.cpp it sends `POST /completion` with the prompt as a list of token ids, `n_predict=1`, `n_probs` and `cache_prompt=false`, and reads `completion_probabilities[0].top_logprobs`; at start it calls `GET /v1/models` and checks the vocabulary size and model name.
- A statement of the conditions that preserve bidirectional attention: each question in a single micro-batch, prompt reuse disabled. Their reference server is SGLang 0.5.22 on an H100 with `--disable-radix-cache --chunked-prefill-size -1`, which means the same thing. For llama.cpp they name a tested build (`4c92c5bfb7`).
- Checkpoints: BF16 safetensors, and GGUF in Q4_K_M, Q5_K_M, Q6_K and Q8_0. The GGUF carries `attention.causal = false`, the single flag that separates this model from the plain Qwen3.5 it was derived from.
- Numbers on the effect of the mask (their blog post, same data and budget, 9B): 91.78 % accuracy causal, 93.13 % block mask, 94.38 % bidirectional over the question. On quantisation: for the 27B model Q5_K_M against BF16 moves their index by −0.019 and +0.208 points, which for us set the expectation that a correct engine at Q4_K_M differs from another only at the level of numerical noise.

## llama.cpp

The adapter's `llama` backend works against a stock llama-server, and llama.cpp honours the model's `attention.causal = false` when the whole question fits one micro-batch. This was our reference. We ran two builds of it on the same GGUF and the same token ids: Vulkan (b13150, `0bc838c75`) and ROCm (b13753, `0d74e79f9`). Their disagreement with each other is what defines "answers the same" in [05-verification.md](05-verification.md). We measured the Vulkan build to be about 30 % faster than ROCm on long questions on this hardware, and used it as the serving engine before this work.

Two older llama.cpp images we had on another machine (ROCm b11371 and Vulkan b11870) cannot load this GGUF at all: `tensor 'blk.0.ssm_beta.weight' not found`. The GGUF was written by a newer converter that stores two pairs of tensors fused (see below).

## Loom

Loom is AMD's runtime and compiler for running model programs on its GPUs (`ROCm/hrx-system`, Apache-2.0). We used SDK 0.3.0: the `hrx-loom==0.3.0` wheel from PyPI, built from `hrx-system` commit `e2c41a7203` (`v0.3.0`). A model is run as a *package*: a set of compiled programs (`.loom` files) plus a model card, generated from a GGUF by a **starter kit**.

The starter kit is `loom-fun/loom-skills` (MIT). Its `loom-port-llm` generator knows the Qwen3.5 hybrid layers (`gen_gdn.py` for Gated DeltaNet, `gen_flash2.py` and `gen_flash2s.py` for attention) and handles most GGUF details through `inspect_gguf.py` and `build.py`. A prebuilt package for the plain Qwen3.5-9B exists (`loom-fun/unsloth-Qwen3.5-9B-loom`); its README reports prompt reading 61–65 % faster than the best llama.cpp on Strix. We did not rely on that number; we measured the package ourselves (docs/03).

Facts about Loom that shaped the work:

- **Text attention is causal only.** In the starter kit, a bidirectional mask existed only for image tokens of one vision model. That work is by a Loom user, `janantos`, in `loom-fun/loom-skills#1742` (branch `gemma3-vision`): a kernel `g_token_vis` computes for every token the last position it may attend to, stored as `%vis`, and the attention kernels mask keys beyond it. The same issue records two pitfalls from his own work that we later met in our form of the problem. Causality sits in three places of the kernel, not one: the softmax mask, the masked P·Vᵀ path that zeroes V past a position, and the "dead block" check; his first version missed the second and produced plausible but wrong output (an error of 2.5 nats on one example), caught only by a NumPy comparison. And the kernel tests (`pc_noncausal_*`) go red if a path stays causal. His mask is for image rows; ours is for whole requests. The names are shared.
- **Probabilities of chosen labels are not served over HTTP.** The Loom server returns `"logprobs": null` always. A row of logits for the last token of a request is available, by a documented mechanism (`loom-skills#736`, `LOGITS.md`: a flag in the model card and one in the request), to a host program that links the library `libloom_text_embed`, which is part of `loom-fun/loom-gufo-extension` (MIT). That library, at the commit we found (`e98bed9`), targets the older Loom SDK 0.2.0.
- **A request must reach the GPU as a single pass for the mask to work.** `ROCm/hrx-system#3581` describes rows cut across read epochs not seeing each other, which is the same condition as the publisher's "single micro-batch".
- **The package generator limits questions to 8192 tokens**, by fifty `index.assume … range(…, 8192)` promises to the compiler in `gen_llm.py` and the layout of the logits output. Raising it needs the kernel tests against NumPy (a broken promise gives silently wrong numbers). We did not raise it.

## What the upstream projects accept

`loom-fun/loom-skills` states in its README that it does not accept pull requests at this time; the one contributor of a comparable change (`janantos`) carries his work as a fork branch and an issue. `loom-fun/loom-gufo-extension` had a pull request from its own author moving the library to SDK 0.3.0 (#15), which was closed on 25 November with "the Loom SDK 0.3.0 uplift was stopped"; its `main` did not move after that. So our changes live as branches of forks, listed with exact commits in [../build/versions.md](../build/versions.md), and are not offered upstream as part of this repository.
