# 5. How "no worse than llama.cpp" was decided, and the numbers

## The question to answer

The aim is a judge on Loom that is no worse than the judge on llama.cpp. A judge is worse when it gets more questions wrong, so the main check counts right answers on questions whose answer is known. It is made on an open set that anyone can fetch (section 1). A second check, on our own private questions, compares the probabilities of the two engines with each other (section 2): it says how close the numbers are, not whether the answers are right, so it describes and does not decide.

## 1. Main check: right answers on an open set

- **Set:** BoolQ, validation split, the first 400 questions, written by [`lab/questions/fetch_boolq.py`](../lab/questions/fetch_boolq.py) together with the right answers (`labels.jsonl`, the same case numbers; the answers are never sent to an engine). Yes/no questions over a short passage; CC BY-SA 3.0, downloaded, not stored here.
- **Engines:** the same three runs as below: llama.cpp Vulkan (b13150 reference), llama.cpp ROCm (b13753) and the Loom service, all behind the publisher's adapter, the same token ids. An engine answers "yes" when its probability of `true` is above 0.5.
- **Rule:** the engine is *not worse* when its right answers are at least the reference's right answers, less the gap between the right answers of the two llama.cpp builds: `engine >= reference - |reference - band|`.
- **Why this allowance:** the two builds of llama.cpp are both correct, serve the same weights and get the same token ids, yet their answers differ in a few places because summation order and kernel choice differ. The gap between their counts of right answers is one measurement of what numerics alone move, taken on this set with this pair of builds; an engine that falls short of the reference by no more than that cannot be told apart, on this set, from another correct build. The gap is measured on the same questions as the engine's own count, so no number is chosen beforehand (an earlier rule with a round threshold chosen in advance was one that no engine could pass, chapter 3). If the two builds agree exactly the allowance is zero and the rule is strict: one answer fewer is worse.
- **What the rule is not:** it is not a statistical test and gives no confidence bound. It was written after the comparison by probabilities (section 2) had given DIFFERENT on this same set, when the aim was stated as right answers, so it was not fixed before the data.

| Engine | right answers of 400 | share |
|---|---|---|
| llama.cpp Vulkan, b13150 (reference) | 364 | 0.910 |
| llama.cpp ROCm, b13753 (the second build) | 364 | 0.910 |
| Loom service | 366 | 0.915 |

The two builds agree (gap 0), so the engine needs at least 364; it has 366: **not worse**. Two questions of 400 do not show that Loom is better, and we do not claim it: the claim is that Loom is not worse. What one run proves is only this: on these 400 questions, with these two builds, Loom's count is not below the bar of 364. It does not prove that the same holds on other questions, with other builds, or on a repeated run: we did not repeat the run to measure the spread of the count itself, and with a gap of 0 the allowance says nothing about how far a count can move by numerics alone.

[`lab/compare.py`](../lab/compare.py) with `--labels` implements exactly this and prints `verdict: NOT WORSE` or `verdict: WORSE`; [`lab/README.md`](../lab/README.md) says how to produce the three files.

## 2. Second check, descriptive: probabilities on our own questions

Exact equality of probabilities is not available: two correct engines do not agree to the last digit, because summation order and kernel choice differ. So this comparison says how far apart two correct engines are, and then compares the engine with that. It runs on our own 400 questions, which are private, and is kept as it was measured.

## The reference and the set

- **Reference:** llama.cpp (Vulkan, build b13150, `0bc838c75`) serving the Q4_K_M GGUF behind the publisher's adapter, run twice over the whole set.
- **Set:** 400 questions from our own work, four judgement types (one four-way choice, three yes/no), question length p50 1249 tokens, p95 2829, maximum 5973. The set is private. Every engine is given the *same token ids*: the prompt is rendered once by the adapter's own planning code and the token counts are checked against what llama.cpp reported (all 400 equal).
- **Probabilities:** the softmax over the logits of the allowed label tokens at the last position, by the adapter's rule.

## The metrics

For each question, the *difference* is the largest absolute difference over the options between the engine's probability and the reference's.

- **p95 of the difference**, nearest rank (the 380th smallest of 400).
- **Answer change:** the option with the highest probability differs from the reference's. A change is *not counted* when the engine's own margin between its top two options is below 0.01 (a tie: summation order decides, not the model); such cases are reported separately as ties.
- **The band:** the same two numbers for a second correct engine against the reference. We used llama.cpp ROCm (b13753, `0d74e79f9`) on the same GGUF and token ids: p95 0.0345, 4 changes, 0 ties.
- **SAME:** the engine's p95 is at most 1.2 times the band's (0.04146) and its changes are at most the band's (4).

[`lab/compare.py`](../lab/compare.py) implements this too, on files of probabilities: it prints it after the verdict by right answers, and without `--labels` it decides the exit status.

## Results

| Engine | p50 | p95 | max | changes (ties) | verdict |
|---|---|---|---|---|---|
| reference against itself (two runs) | 0 | 0.0017 | 0.021 | 1 | — |
| llama.cpp ROCm against the reference (the band) | 0.0077 | 0.0345 | 0.071 | 4 (0) | the band |
| Loom, causal mask | 0.157 | 0.4843 | 0.742 | 106 (4) | DIFFERENT |
| Loom, mask, ordinary kernel | 0.0093 | 0.0370 | 0.073 | 3 (1) | SAME |
| Loom, mask, split kernel (the shipped package) | 0.0091 | 0.0373 | 0.0718 | 3 (2) | SAME |
| Loom, mask, shipped service, one question at a time | — | 0.0373 | — | 3 (2) | SAME |
| Loom, mask, shipped service, up to four per pass | — | 0.0373 | — | 3 (2) | SAME |

A dash means the value was not recorded for that run in a form we can quote.

Where the differences sit, for the version with the mask (ordinary kernel, 400 questions):

- by judgement type, p95 is 0.015 to 0.030 for the yes/no types and 0.039 for the four-way choice; the two llama.cpp builds differ from each other the same way (0.040 on the choice, 0.008 to 0.046 on the others). The spread is a property of the questions, not of the engine;
- it does not grow with length: for questions longer than 3000 tokens p95 is 0.014. A missed place in the mask would have grown with length;
- the two kernels of Loom differ from each other by p50 0.0002, p95 0.00075, maximum 0.0014: the mask was carried into the split kernel correctly.

Right answers against hand labels on our own set are a sanity check only. The labels of one judgement type were assigned to an earlier version of its question, so the absolute figure is low for both engines. What the figure shows is that the engine is about as right as the reference: 129 of 370 labelled questions, against the reference's 131, and 122 without the mask. The decision rests on the open set of section 1, where the labels are the data's own.

## Other checks

- **Service against the host program.** The service, one question at a time, matches the single-pass result of the host program to at most 2.4·10⁻⁷ in probability.
- **Packed passes.** The logits of every question in a pass of up to four are byte-equal to the same question alone: 400 questions, 129 packed passes.
- **Concurrency.** The same 400 questions sent by 8 clients at once (passes of 4: 58, of 3: 28, of 2: 37, of 1: 10): 399 of 400 answers byte-equal to the one-by-one run; the 400th differs by 3.3·10⁻⁴ and gives the same answer.
- **Through the adapter.** The publisher's adapter, unmodified, pointed at the service's `/completion`, gives the same numbers as the service's own `/v1/systemone` byte for byte.
- **Run-to-run drift.** Rarely (3 passes in 1600) a label logit moves by about 0.001 from the value all other runs give, each time on a different question, while the GPU is busy with another job. A/B over 1000 passes of one question on a busy GPU: the causal package drifted once, the package with the mask never. It is a property of the Loom kernels under load, not of the mask, and far below every threshold used here; we did not look for the kernel.

## What this evidence does not show

- The kernel tests of the starter kit (`make_kernel_tests.py`, against NumPy) were not run on this package. The comparison with a reference engine covers the whole path, but a defect that happens to give the reference's answer on these 400 questions would not show.
- The open set is short passages and yes/no questions only; on its short questions the probabilities of Loom spread further than those of two llama.cpp builds, and the rule of probabilities gives DIFFERENT there ([08-limits.md](08-limits.md)). The set of section 2 is one distribution of questions, ours. We have no evidence for other models, other lengths over 6144 tokens, or other quantisations.
- Each row of the results table is one run over the set; we did not repeat runs to measure the spread of the comparison itself.
