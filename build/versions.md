# Versions: what was built from, exactly

Everything below is pinned by commit or checksum. Our changes are carried as branches of forks of two repositories; the
forks are published together with this repository (see the last section).

## Sources

| Part | Upstream | Base | Our branch | Built from |
|---|---|---|---|---|
| Loom SDK | [ROCm/hrx-system](https://github.com/ROCm/hrx-system), Apache-2.0 | tag `v0.3.0`, `e2c41a720363911c04606ce0f4417e2d55630352` | none | the base |
| package generator ("starter kit") | [loom-fun/loom-skills](https://github.com/loom-fun/loom-skills), MIT | `main` of 21 Dec 2026, `ccb275c0b1ab63607418b4fd886d4fd1da19a2a1` | `judge/qwen35-bidirectional`, 13 commits, tip `4fc1096d7f4b0b55108cf43c0fb07f979d513a75` | **`1a3115a5f9bc548af3202db5b1b20095bce70d11`** (the production package). The tip `4fc1096d` was not built into a package. |
| host library `libloom_text_embed` | `loom-embed/` of [loom-fun/loom-gufo-extension](https://github.com/loom-fun/loom-gufo-extension), MIT, `e98bed995cbc50b09f18c21cd1a1c11cda587113` (version 0.3.7) | `5468821e76d8bd66c2da0f9ebf42b9e81ecf8008`: that directory split out with `git subtree split` (same files as upstream's `loom-embed/`, new commit hashes) | `judge/multi-row-prefill`, 15 commits, tip **`048dc0ac9c1ed76fc4b3b86b8e1091b6d8665b93`** | the tip |
| the same library in the extension's own layout | same upstream, `e98bed9` | `e98bed9` | `judge/embed-sdk-0.3.0` `30eb5a98bd9c3988ad31d8242387b0f143abc036`: the SDK 0.3.0 port plus Nix files, but not the later commits (`rows_prefill`, memory counters, `row_begin` wait) | not used in production |

The library's commits, oldest first: `510cfcc` SDK 0.3.0 port, `fc930bd` no forced `preload`, `ae8e537` pin of the SDK,
`7ed3152` and `d650a12` refusals of non-causal prompts that are not whole, `9466eaf` repository layout, `f1fb122`
`rows_prefill`, `d292d96`, `e7a8fa6`, `e259a42` memory counters, `trim_idle`, `advance`, `9d5143d` and `7a0160c` (an attempt
and its revert), `c90c349` `row_begin` waits for a deferred reservation, `dcf3688` changes after review, `048dc0a` the
committed-bytes counter.

The starter kit's commits, oldest first: `92f5f8fc` detection of fused tensors and `attention.causal=false`, `86e24908`
split of `ssm_beta_alpha`, `6bc4748f` BF16 helper, `081d9d8c` `g_split_qkv_gate`, `c0b2dca6` non-causal requests,
`b0ada5a6` an escaped-quote fix, `7df655e1` O(1) `g_token_vis`, `6dd7a244` the mask in the split kernel, `7d5bbdbc` and
`7e078493` refusals and comments, `6bcc8304` no split-K scratch in prefill epochs of such a package, `1a3115a5` padding
tokens kept in the fallback list, `4fc1096d` host contract written down.

## Model files (revision `fae554a1c08d675c1a4cfda91f3106bef101b604` of `t-tech/T-Decision-1-9B-GGUF`)

| File | Bytes | sha256 |
|---|---|---|
| `T-Decision-1-9B-Q4_K_M.gguf` | 6 880 893 024 | `f08ee0f121ad7eb4ca7bdd611e7dc0b87c9313571a4bf3b4373c0b4397aa7e5e` |
| `src/tdecision_adapter.py` | 19 917 | `012114fc738decb68edfb3ec072d3a7691c74ec41108c75e5306982dfa65328e` |
| `tokenizer/tokenizer.json` | 12 807 982 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer/new256-profile.json` | 7 120 | `7419191ca6eab0052bac819d0b113dc500eb84d1be1ea6437651577ce75f94cc` |

The other files of `tokenizer/` and their checksums are listed in `fetch_model.sh`, which checks every one. The adapter's
checksum is also the one the model repository serves at that revision (re-read on the day of this write-up).

## Wheel and tools

| What | Version |
|---|---|
| `hrx-loom` | 0.3.0, wheel `hrx_loom-0.3.0-py3-none-manylinux_2_39_x86_64.whl`, sha256 `6252bb0df262351175bdb2c4aaca22ffa63d80d791659aa4d2fa5c92a0af426f`; it ships `loom-opt` and `loom-serve` |
| `gguf` (Python) | 0.19.0 in the rebuild that matched the production package (see BUILD.md, step 4); the production build itself did not record it |
| builder image | `Dockerfile.builder`: Ubuntu 24.04, `clang-22`, `lld-22`, `llvm-22`, `g++-13`, `git`, `python3`; CMake and Ninja are installed by `build-library.sh` |
| service image | `service/Dockerfile`: Ubuntu 26.04 (glibc 2.38 or newer is needed by the library); `numpy 2.5.5`, `transformers 5.27.0`, `tokenizers 0.23.3`, `httpx 0.29.0`, `jinja2 3.1.6` |

## The machine of the measurements

Ubuntu 26.04.1, kernel 7.0.0-44, Docker 29.10.1, kernel parameters `amdgpu.gttsize=122880 ttm.pages_limit=31457280 amd_iommu=off init_on_alloc=0`, `/dev/kfd` and `/dev/dri` passed to the container, stock 8 MiB locked-memory limit. Memory size, GPU firmware and host ROCm version were not recorded.

## The package that ran in production

Read from its `llm_config.json` and `model.json`: `non_causal: true`, `draft: null`, `prefill_capacity` 6144, `context_capacity` 6144, 4 rows, SDK 0.3.0 from PyPI with the wheel checksum above and `hrx_system_sha` `e2c41a720363911c04606ce0f4417e2d55630352`. The field `generator.skills_commit` reads `unknown`: the generator does not record its commit, so the commit above is known from the build record, not from the package.

## Where our branches live

The forks are published together with this repository:

| Fork of | Fork | Branch |
|---|---|---|
| `loom-fun/loom-skills` | https://github.com/hurt-ai/loom-skills | `judge/qwen35-bidirectional` |
| `loom-fun/loom-gufo-extension` | https://github.com/hurt-ai/loom-gufo-extension | `judge/multi-row-prefill` |

The library branch is the `loom-embed/` directory of the extension split out with `git subtree split` (see the table
above), so its files sit at the root of the branch; the base commit named in the table is a commit of that split, and its
hash does not exist upstream. `judge/embed-sdk-0.3.0` is not needed to build the production package.
