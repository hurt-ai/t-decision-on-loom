# 3. What goes wrong when you try this, and why

This chapter lists the obstacles a person meets when putting this model on Loom, in the order they appear, with the symptom, the cause and the fix. Everything was measured on the same 400 questions unless stated. "Reference" is llama.cpp (Vulkan) behind the publisher's adapter; label probabilities are the softmax over the logits of the allowed label tokens, by the adapter's own rule. Chapter 5 defines the comparison metrics; here it is enough that *p95 of the per-question maximum probability difference* is the number to watch, and that two correct llama.cpp builds differ by 0.0345 in it.

## The reference matches itself only up to a floor

Two runs of the reference disagree by p95 0.0017 (maximum 0.021), and one answer flips in 400. No other engine can be required to match the reference more closely than the reference matches itself.

## Loom is fast on this workload, but the model's own weights do not load

With the prebuilt package of the plain Qwen3.5-9B (same matrix shapes as the model, causal mask) Loom reads a question in p50 0.81 s, p95 1.88 s, against the reference's 1.16 s and 2.97 s. The speed is there. The model's own GGUF cannot be dropped into that package: the loader stops on `blk.0.attn_qkv.weight`. The newer llama.cpp converter that wrote the GGUF stores the linear-attention projections fused (`attn_qkv_gate`, 4096×12288, instead of `attn_qkv` and `attn_gate`; `ssm_beta_alpha`, 4096×64, instead of `ssm_alpha` and `ssm_beta`) and keeps the output head in BF16.

## The package generator fails three times, one at a time

The starter kit knew fused tensors only on the path of one other model family. Each failure shows only at the first request to a running server, and each needs a rebuild:

1. `ssm_alpha` missing. `ssm_beta_alpha` must be split into F32 `ssm_beta` and `ssm_alpha` at load time, from Q4_K data.
2. Undefined symbol `@g_bf16_values`. The helper was emitted only for safetensors, or when BF16 came from the matrix-vector accounting; the head kernel is not in that accounting, so any GGUF with a BF16 head produced a program that did not compile.
3. Undefined symbol `@g_split_qkv_gate`. The wrapper demanded hyper-connections, which this model does not have.

After the third, the remedy is to stop discovering these by starting a server: `loom-opt <program>.loom --pass=canonicalize` on all five programs of a package lists every undefined symbol at once. A package built without the third fix fails it with `SYMBOL/002`, so the check catches what it should. The repaired package answers "17*23" with "391".

Two smaller costs in the same stretch: an escaped-quote typo in a generator (`f\\'\\'\\'`) broke the first build with the mask, so every changed generator is now byte-compiled before it is copied to the build machine; and a profiling script failed three times because only one folder of the benchmark scripts had been copied while the scripts read data from sibling folders.

## The host library does not build against SDK 0.3.0, and then does not open the package

Loom serves the logits row of the last token only through `libloom_text_embed`, written for SDK 0.2.0. Against 0.3.0 it gave 11 errors in 5 places: the catalogue of epoch shapes is gone (replaced by capacity checks on the model), HAL transfers moved to per-operation regions that must live until the batch is submitted, and snapshot blocks became a sequence. After the port it built (168 of 168 steps) and exported 45 `loom_text_embed_*` symbols.

It then refused to open the package. When the locked-memory limit is below 64 MiB (a container's default is 8 MiB) the library switched weight reading to `--parameter_mode=preload`; in 0.3.0 that mode exists only as `debug-preload`, while the Loom server in the same container loaded the same package in its default mode. Removing the forced switch fixed it. The compiler could not have caught this: it is a string passed as a flag, not a type.

## Without the mask the numbers look right and the answers are not

A small host program (open the package, prefill one whole question, read the label logits) allowed the first comparison, with the causal mask. Accuracy against hand labels was close to the reference's (122 correct of 370 against 131), which shows that tokens and logits row are right. But 110 of 400 answers differed and the probabilities differed by p95 0.49. The model was being run with a mask it was not trained with. On our questions this costs about 2.4 percentage points of accuracy; the publisher reports 2.6 on theirs.

## The mask in the ordinary attention kernel is correct and too slow

For a model whose GGUF says `attention.causal = false`, the package is marked non-causal; `g_token_vis` writes for every token the last position of its question; the attention kernel masks keys beyond it, in the three places the other contributor had listed. Result: p95 0.038, four answer changes in 400, 129 of 370 correct against the reference's 131. The mask is right. The time is not: p50 1.50 s, p95 5.02 s, maximum 18 s, against the reference's 2.97 s at p95.

## Two assumptions that were wrong

**A pass threshold chosen before measuring.** The first rule was "p95 no larger than 0.02", picked as a round, strict number. Two correct llama.cpp builds differ from each other by p95 0.0345 on this data, so no engine could pass. The band was then measured first-hand (a temporary ROCm llama.cpp against the Vulkan reference, 400 questions), and "answers the same" became "within the band of two correct engines": p95 at most 1.2 times the band, and no more answer changes than the band shows. The threshold had been a guess without a ruler.

**The wrong thing blamed for the slowness.** The quadratic `g_token_vis` (a loop forward to find the end of each run) looked like the cause of most of the 18 seconds. Making it O(1), by reading the token's span from the info word, gained about 10 %, with logits byte-identical in 240 of 241 cases. The real cost was the ordinary kernel itself: at head size 256 the query and the output accumulator do not both fit in 256 vector registers, so that kernel re-reads Q from global memory on every tile of 32 keys.

## The split kernel is the fast path, and the starter kit's mask did not cover it

The starter kit has a second attention kernel that avoids the re-reads: it splits the head over two waves of 128 dimensions, and each wave keeps its half of Q in registers for the whole pass. For this model (head size 256, 16 query heads over 4 key-value heads: 1024) the generator selects it, and the other contributor's mask never touched it. Putting the same four masks into it, by replacements in the generated kernel text with a check on the number of matches, gives p50 0.74 s, p95 1.69 s, maximum 3.78 s, p95 difference 0.0373, 129 of 370 correct. It differs from the ordinary kernel by p95 0.00075, so the mask is carried correctly.

The comparison rule needed one more change. The run came out DIFFERENT by one answer (5 changes against an allowance of 4). Four were the same as for the second llama.cpp. The fifth was a question where the engine's own top two options were 0.3672 and 0.3655; the ordinary kernel, which differs from the split one by 0.001 there, kept the other answer by 0.0002. A rule that counts a flip between two options 0.0002 apart measures rounding, not the engine. It now ignores a change when the engine's own margin is below 0.01 (two llama.cpp builds typically differ by 0.0077), applies the same to the band, and lists such cases separately. With it: split kernel 3 changes and 2 ties, ordinary kernel 3 and 1, second llama.cpp 4 and 0, Loom without the mask 106 and 4.

## Memory is larger than the package needs

The generator's memory estimate was 17 GB and the server refused to start with less than 20. The package's own program explains the difference (scratch of the largest command at epoch 6144, from the function in `build.py` that records each allocation): 3.91 GiB of scratch, of which 1.5 GiB is `%pacc`, the partial sums of split-K attention used only for decoding and short chunks, which a bidirectional judge never takes. The rest is read buffers (about 2.4 GiB), the default key-value pool (73 728 positions, 2.2 GiB, where one row of at most 8k positions needs about 0.25 GiB) and the weights (6.4 GiB): about 9 GiB in all, the range of llama.cpp (9.7 GiB projected by its load log). Removing `%pacc` from the prefill epochs of non-causal packages takes scratch to 2.16 GiB instead of 3.67 and the budget threshold to 16 GB instead of 18. The first attempt failed with `DATA_LOSS` on load because the fallback list still held tokens it should not; the second worked.

Footprint still grew while the 400 questions ran, from 6.9 to 14.8 GiB: Loom keeps a cache of working areas, and only the server's own loop returns it. The library had no such return. Two additions fix it: `loom_text_embed_trim_idle` after each pass, and in `row_begin` a wait and retry of the deferred reservation that follows a release (up to 5 seconds). With both, the 400 questions run at no more than 8.98 GiB, with the same answers and time.

## Packing several questions into one pass is correct and gains little

The package can hold several rows. `rows_prefill` puts whole questions of several rows into one epoch (each is a whole question, so the mask holds), and the logits of each question in a pass of up to four are byte-equal to the logits of the same question alone. Over 400 questions the time is 350.4 s one by one and 336.0 s in 129 passes of up to four, a factor of 1.04. A question of 1000 tokens already fills the GPU: packing helps against waiting in a queue, not against compute. It is kept for that reason (the service packs what has arrived and never waits for a pass to fill), but it is not a speed-up.
