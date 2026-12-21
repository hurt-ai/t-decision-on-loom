# 7. What we would tell the next person

Each item is something that cost us time, with what to do instead.

**Measure the spread of two correct engines before writing the pass rule.** We set a threshold first (p95 0.02) and found out afterwards that two correct llama.cpp builds differ by 0.0345. A rule written without that ruler either rejects every engine or is arbitrary. Run the reference twice and run a second correct engine once; the rest follows.

**Give every engine the same token ids.** Render the prompt once, with the publisher's own planning code, and hand the ids to all engines. Then a difference in the answer cannot come from the tokenizer or the chat template, and a count of tokens per question is a free consistency check (ours matched in all 400).

**Count a flip on a near-tie as a tie.** When the engine's own top two options are within 0.01, which of them wins is decided by summation order. A rule that counts those flips measures rounding. List them separately and keep the rule on the rest.

**Check that a package links before you start a server.** Missing symbols appear at the first request, one at a time, after a rebuild. `loom-opt <program>.loom --pass=canonicalize` on every program of the package lists them all at once, and it fails on a package that is known to be broken, which is the property you want from a check.

**Profile before you blame.** The attention was 2.4 % of the read time on the unmasked package; weight matrix multiplications took about three quarters (k-quant GEMM 74.8 %). So a mask that needs about twice the attention work is nearly free *if* the kernel does not re-read Q. We lost a day believing a quadratic helper was the cost; the kernel choice was.

**The kernel selection is part of the mask.** The generator picks a different attention kernel for head size 256 with this ratio of heads, and a mask written for the other kernel silently does nothing for yours. When you carry a mask over, find out which kernel your model is routed to, and test that one.

**Causality is in more than one place.** In the attention kernel of the starter kit it sits in the softmax mask, in the masked P·Vᵀ path that zeroes V and in the dead-block check. Another contributor's first version missed the second place and produced output that looked right and was wrong by 2.5 nats on an example; only a comparison against NumPy caught it. Run the kernel tests, or compare against a reference on enough real input to see a wrong path.

**Read the memory out of the program, not out of the estimate.** The generator's estimate of 17 GB hid a 1.5 GiB buffer this model never uses and a default key-value pool 9 times larger than needed. The allocations of the compiled program are listed by one function; add them up. And measure the footprint at the end of a run, not at the start: a cache of working areas grew it from 6.9 to 14.8 GiB over 400 questions, and the budget given at open time does not limit it.

**Refuse, never fall back.** For a model that depends on its mask, a question that does not fit one pass must be refused. A silent cut or a silent causal fallback returns a believable answer from a model that is in the wrong configuration. Every refusal in this service is an HTTP status with a reason.

**A flag passed as a string is not checked by the compiler.** The library forced a parameter mode by string, and a new SDK version had removed it. Grep for every such string when you port.

**Keep the publisher's code in the path.** The service imports the publisher's adapter unchanged and replaces only the engine call. It cost nothing, kept the contract exact, and let us check the whole path by pointing the adapter at the service and comparing byte for byte with the direct answer.

**Do not build for throughput you have not measured.** Packing four questions per pass was correct and gained a factor of 1.04, because a 1000-token question already fills the GPU. It is useful against waiting in a queue, not against compute. Do the experiment first and then decide how much service to build around it.

**Decide on a shadow period consciously.** We swapped the judge directly, relying on the lab comparison and a one-command rollback. It worked, and it cost three 502s in the minute of the swap and gave no comparison of old and new on the same live questions. Know which of those you can afford.
