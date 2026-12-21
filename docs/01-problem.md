# 1. The problem

## What we use the model for

We run a set of coding agents that make many small, repeatable decisions about pieces of text: does this commit message say what changed, did this letter leak internal detail, is this agent asking permission it does not need. A person could answer each in a second, but there are thousands of them, and a prompt to a general chat model gives an answer that is hard to compare between runs and carries no measure of how sure it is.

T-Decision-1 is built for this. Given a context (`state`) and a set of named questions, it answers each question with a probability over a closed set of options, a yes/no, or a score. The publisher defines one request format, `POST /v1/systemone`, and ships a small adapter (`tdecision_adapter.py`) that turns it into calls to an inference engine and back. For us the probability is the point: a decision with 0.99 behind it and one with 0.55 behind it are handled differently.

We run the 9B variant, quantised to Q4_K_M, as a local service. Our judge sits on a shared AMD Strix Halo machine, where the GPU has to be shared with other jobs and the whole service has about 9 GiB to live in.

## What makes this model different from an ordinary chat model

Two things, and both decide which engines can run it.

**Bidirectional attention inside a question.** The model card states that "full-attention layers see the whole question in both directions; Gated DeltaNet layers remain causal". The publisher's own comparison (blog post, same data and training budget on Qwen3.5-9B) gives 91.78 % accuracy with a causal mask, 93.13 % with a block mask and 94.38 % with full bidirectional attention over one question. The model is trained with that mask, so serving it with the usual causal mask is not "slightly worse quality": it is running the model outside the setting it was trained for. The model file says so itself: the GGUF carries `attention.causal = false`.

A consequence the card spells out: each question must be processed in a single pass with prompt reuse disabled. If an engine splits a question across two prefill chunks, the early tokens never see the later ones.

**The answer is a probability of a label, not text.** The model is read at one position. The prompt ends where the answer would begin, and the answer is the softmax over the logits of the allowed label tokens at that position. An engine that only generates text, or only returns the top few log-probabilities, cannot give the adapter what it asks for: the adapter wants the score of every label it named and refuses the answer if one is missing.

## What we wanted

1. Answers no worse than the reference engine's: no more wrong answers on questions of known answer, within the spread that two correct builds of the reference show between themselves. The probabilities are compared too, as a description: close to the reference's up to numerical noise.
2. Faster reading of a question than the engine we ran at the time. A typical question is about 1250 tokens; 95 % of ours are shorter than 2829 tokens; the longest we saw was 5973.
3. No more GPU memory than the engine we ran at the time (9.7 GiB for llama.cpp with its default context).
4. The publisher's request and response format unchanged, so that nothing on the calling side has to know which engine is behind it.

The interest in Loom was speed. AMD's Loom runtime compiles model programs into kernels for the GPU and publishes a starter kit that generates such programs for common model families; on Strix Halo its authors report a clear lead on prompt reading over llama.cpp. Reading the question is exactly what dominates our workload: one prefill pass, one output position.

## Why this was not a matter of "just running it"

Loom's text path in the starter kit was causal only. Its bidirectional attention existed only for image tokens of one vision model (Gemma 3), implemented by another contributor. And the Loom server returns `logprobs: null`; probabilities of chosen labels were reachable only through a host library meant for another project and written for an older Loom SDK. The details are in [02-prior-art.md](02-prior-art.md); what we did about each is in [03-attempts.md](03-attempts.md) and [04-design.md](04-design.md).
