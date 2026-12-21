# 6. The service on a real machine

The service described in chapter 4 has been the only judge on a shared Strix Halo machine since 18 December, answering our agents' questions. This chapter records how it was put there and what was observed. It is one deployment on one machine; read it as an existence proof, not a benchmark.

## Shape of the deployment

- One container, image built from `service/Dockerfile` (Ubuntu 26.04: the library needs glibc 2.38 or newer), started with `--restart unless-stopped`, `/dev/kfd` and `/dev/dri` passed through, stock 8 MiB locked-memory limit, `seccomp=unconfined`.
- The library, the package, the weights, the tokenizer and the publisher's adapter file are mounted read-only; nothing but `judge_service.py` is baked into the image. Python packages in the image are pinned to the versions of the publisher's adapter image (`numpy 2.5.5`, `transformers 5.27.0`, `tokenizers 0.23.3`, `httpx 0.29.0`, `jinja2 3.1.6`).
- The service answers on the address and port the previous judge used and under the previous model name (`--alias T-Decision-1`; the adapter compares the model name with what the caller asks for and refuses on a mismatch, and all 400 requests of the first lab run through the adapter came back as 422 for exactly that reason). Callers changed nothing.
- The earlier judge (llama.cpp with the publisher's adapter in a second container) was stopped, kept for a day or so as a rollback, and then removed. The rollback was one command.

## Memory

The Loom pool occupancy measured over the 400 questions is at most 8.98 GiB after the fixes of chapter 3, against 14.8 GiB before them. llama.cpp on the same GGUF projects 9896 MiB, 9.7 GiB, by its own load log. Whole-machine GPU memory (GTT) while the machine also runs other jobs read 79.5 GB with llama.cpp serving and 73.4 GB right after the switch; it moves with those other jobs and is not a measure of the service.

The `--memory-bytes` budget (16 GB) is a ceiling for a check when the package is opened. It does not change what the service occupies.

## Live traffic

Over the first two days (18 December 10:46 to 20 December 10:02, image `730b7ea`, 47 hours up):

| | |
|---|---|
| passes | 7441, every one a single question (concurrency never got two questions into the queue together) |
| pass time | p50 0.79 s, p90 1.57 s, p95 1.68 s, p99 1.95 s, maximum 2.87 s |
| question length | 64 to 5973 tokens, p50 1356 |
| failed passes and handler exceptions | 0 |

From the caller's side, 1423 judgements in the same period: 5 refusals with 413 (questions of 6234 to 9555 tokens, longer than the pass; all within one hour on 18 December, none after), 3 answers of 502 inside the minute in which the container was swapped, and 2 timeouts before the swap.

After the second image (below), one more day: 3011 passes, p50 0.79 s, p95 1.59 s, p99 1.80 s, maximum 2.80 s, no failed pass, the longest question 4104 tokens, and no 413, 502 or timeout on the caller's side in 212 judgements.

For the speed of the service alone, with the other jobs of the machine idle and 400 questions one by one: p50 0.61 s, p90 1.31 s, p95 1.41 s, maximum 2.91 s.

## How it was switched

There was no shadow period. The plan had been to run the new service next to the old one on a second port and compare, and then switch. We switched directly instead: the comparison on 400 questions was already done in the lab, the live questions are what the judge is for, and one command put the old container back. The cost of that choice is the three 502s in the minute of the swap, described above, and no comparison of old and new on the same live questions. If you cannot afford either, do the shadow period.

The first live question after the swap was answered in 0.7 s. A second switch (to an image with fixes after review, about five seconds of downtime) was checked the same way: the first question was answered in 0.2 s.

## Review

Two review rounds of the changes found 18 issues in the library, starter kit and lab (2 serious in the library, 1 in the starter kit, 1 in the lab) and 11 in the service (5 serious). Sixteen of the first and all eleven of the second were fixed with a test that failed before the fix; one finding was disputed because the contract with the host is documented instead, and one older defect was deferred. A final read of the service found one more: a request body that stops half way closed the connection without any HTTP response; it now gets 408 or 400. The fixes of the service round: the scheduler no longer hangs silently (a wait limit; `/health` sees a stuck pass), a question longer than the epoch at the head of the queue is refused, a failure in `trim_idle` does not drop a finished answer, a token outside the vocabulary and an unbounded body are rejected at the door, a non-number in a logits row gives 502.

## The limit on length, and why we kept it

The generator's own limit is 8192 tokens (fifty compiler promises in `gen_llm.py`); the package here uses 6144. On our mixed Russian, English and code text a token is on average 3.35 characters, so 8192 tokens is about 27 thousand characters, 12 to 15 pages. Our longest question is 5973 tokens and 95 % are under 2829. Raising the limit would mean changing the promises and running the kernel tests against NumPy, because a broken promise gives silently wrong numbers; we decided not to, and to make the service refuse a longer question with an explicit 413, so that nothing is ever answered with a mask that was cut.

## Rollback

Stop and remove the container, and start the previous judge with the command that started it before. Keep the previous image and weights on the machine for as long as you may need this.
