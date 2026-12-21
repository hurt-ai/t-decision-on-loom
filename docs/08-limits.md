# 8. Limits

What does not work, what was not tested, and what cannot be reproduced from this repository.

## What cannot be reproduced from here

- **The 400-question comparison of probabilities.** The questions are ours and are not published; only the method is ([05-verification.md](05-verification.md), section 2) and the tool that applies it ([../lab/compare.py](../lab/compare.py)). The main check, right answers on the open set BoolQ, can be repeated by anyone: `lab/questions/fetch_boolq.py` fetches the questions and their right answers, and [../lab/README.md](../lab/README.md) says how to run the three engines and compare them.
- **Our production numbers.** They come from one deployment on one machine that also runs other GPU jobs. Another machine will give other numbers.

## Spread of probabilities on short questions

On the 400 open BoolQ questions the rule of probabilities of section 2 of [05-verification.md](05-verification.md) gives **DIFFERENT**: p95 0.0214 against a limit of 0.01129, and 3 answer changes against 0 for the two llama.cpp builds (the band's p95 is 0.0094). The probabilities of Loom stray further from the reference than those of the second llama.cpp build do, and more so the shorter the question. By quarters of the rendered prompt length, shortest to longest, p95 of the per-question maximum label-probability difference:

| Quarter by length | Loom against the reference | the two llama.cpp builds (the band) |
|---|---|---|
| shortest | 0.031 | 0.009 |
| second | 0.027 | 0.007 |
| third | 0.022 | 0.010 |
| longest | 0.015 | 0.010 |

There is no shift: the mean difference with its sign is −0.0004. Of the 400 answers, 4 change between Loom and the reference (3, and 1 more on a tie); in all four the reference itself is at 0.47 to 0.51, so they are questions on which the model has no opinion, and in Loom the probability is 0.49 to 0.51 there. The run with the right answers counts 366 right for Loom against 364 for both builds of llama.cpp ([05-verification.md](05-verification.md), section 1): the wider spread did not make the answers worse on this set. On our own, longer questions the same comparison gave p95 0.0373 against a band of 0.0345 ([05-verification.md](05-verification.md), section 2).

## What was not tested

- **Hardware.** Only AMD Strix Halo. The machine's total memory, GPU firmware and host ROCm version were not recorded; the kernel parameters are in the README.
- **`seccomp=unconfined`.** The container runs with it. Whether it is needed was not tested.
- **Models and quantisations.** One model (T-Decision-1-9B) and one quantisation (Q4_K_M). The package generator changes for fused tensors, the BF16 head and the mask were exercised only on this checkpoint; on other models of the starter kit the removal of the split-K buffer was checked only to the extent that the same configuration *without* the non-causal flag gives a byte-identical program.
- **The kernel tests of the starter kit** (`make_kernel_tests.py`, against NumPy) on this package, and the tests of the other contributor's non-causal path (`pc_noncausal_*`). The comparison with a reference engine covers the whole path on 400 questions, not each kernel.
- **The tip of our starter-kit branch.** The package in production was built from an earlier commit of that branch (`1a3115a5`, see `build/versions.md`). The later commit (`4fc1096d`, changes from review: the host contract in a comment, a refusal with a reason, its own minimum for `%pml`) has not been built into a package or run. By review it changes one line of the program.
- **The Nix build** of the extension and the extension's own tests. The library is built with CMake and the same flags.
- **A request path that imports a checkpoint** (restoring a saved state of a row). The library's author handled it in an attempt at the SDK 0.3.0 port that was later stopped; our port does not, and our service never uses it, so a defect there would not show on our traffic.
- **The wait for a deferred reservation** (`row_begin`, up to 5 seconds) under heavier load than a single question at a time. In production every pass was one question.

## What the design refuses or does not do

- Questions shorter than 64 tokens after rendering are refused, and so are questions longer than 6144 tokens (the epoch). The package generator's own limit is 8192.
- The mask does not reach the split-K kernels, so a non-causal prompt shorter than 64 tokens would be read causally by them. The library refuses such a prompt instead; the service refuses it before the library does.
- No image input, no generation: one token of output, one logits row.
- One package shape (context 6144, epoch 6144, pool 8192, four rows). Other shapes need a new package.

## Known defects and loose ends

- **Run-to-run drift of about 0.001** in one label logit, in 3 passes of 1600, under GPU load from another job. It comes from the Loom kernels and is far below the thresholds used; the kernel was not found.
- **A dead function** `loom_text_embed_select_parameter_mode` remains in the library after the forced parameter mode was removed.
- **The package does not record the generator's commit**: `generator.skills_commit` reads `unknown`. Reproducibility rests on the build log and on `build/versions.md`.
- **The production package was built before its command was written down.** The command in `build/BUILD.md` was checked afterwards by rebuilding the package from it: all eleven files matched the production package by sha256, except a comment line naming the config file.
- **Batch inputs of the library** (`decode_batch`, `verify_batch`) do not check row indices. This is an upstream defect; the `row_*` path used here does not go through them.
- **Overlap with another contributor's work.** The mask here has the same name and mechanism as the image-row mask in `loom-fun/loom-skills#1742`, and the two touch the same files. We compared the lists of files and names, not the code line by line, and cannot say that the two masks are equal in meaning.

## Upstream

None of our changes is merged anywhere. `loom-skills` does not accept pull requests at this time; the pull request that moved the library to SDK 0.3.0 upstream was stopped by its author. Our changes are carried as branches of forks (see `build/versions.md`) and as a diff against the pinned bases.

## License

The code in this repository is under the MIT license ([../LICENSE](../LICENSE)). The BoolQ questions that `lab/questions/fetch_boolq.py` produces are CC BY-SA 3.0 data, downloaded and not stored here.
