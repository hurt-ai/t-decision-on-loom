# t-decision-on-loom

Serving the [T-Decision-1-9B](https://huggingface.co/t-tech/T-Decision-1-9B) decision model on an AMD Strix Halo GPU with the [Loom](https://github.com/ROCm/hrx-system) runtime, behind the same `POST /v1/systemone` endpoint that the model's publisher ships for SGLang, vLLM and llama.cpp.

T-Decision-1 reads a context and one or more questions and returns, per question, a probability over options, a yes/no, or a score. It was trained with **bidirectional attention inside a question**: in its full-attention layers every token of the question sees every other token of the question, in both directions, while its Gated DeltaNet layers stay causal. An engine that applies the usual causal mask to such a model still returns plausible numbers, but they are different numbers. On our question set, 106 of 400 answers changed when the mask was left causal.

Loom had no such mask for text, and no way to return the probabilities of chosen labels over HTTP. This repository is the write-up and the code of how we added both, how we checked that the answers are no worse than a reference engine's, and how the result has run as a production service.

## Result in numbers

The aim was a judge on Loom that is no worse than the judge on llama.cpp. The main check counts right answers on an open set anyone can fetch: BoolQ, validation split, the first 400 yes/no questions, with the answers the data carries. Same weights and same token ids for every engine, all behind the publisher's adapter; an engine answers "yes" when its probability of `true` is above 0.5.

| Engine | right answers of 400 |
|---|---|
| llama.cpp Vulkan b13150 (the reference) | 364 (0.910) |
| llama.cpp ROCm b13753 (a second correct build) | 364 (0.910) |
| Loom with the mask, service | 366 (0.915) |

Not worse means: at least the reference's count, less the gap between the counts of the two llama.cpp builds (here 0, so the bar is 364). Loom has 366. Two questions of 400 do not make it better, and we do not say it is. The rule and why it is this one: [docs/05-verification.md](docs/05-verification.md); how to repeat the run: [lab/README.md](lab/README.md).

On the 400 questions of our own the same engines were compared by their probabilities (four judgement types; the set is private and is not in this repository). This is the descriptive check; the numbers are measured against the publisher's adapter in front of llama.cpp (Vulkan build):

| Engine | p95 of the per-question maximum label-probability difference | answer changes, ties excluded |
|---|---|---|
| llama.cpp ROCm b13753 against the Vulkan reference (the band of two correct engines) | 0.0345 | 4 |
| Loom without the mask | 0.4843 | 106 |
| Loom with the mask, service, one question at a time | 0.0373 | 3 |
| Loom with the mask, service, passes of up to four questions | 0.0373 | 3 |

The rule for this table is: p95 no larger than 1.2 times the band of the two llama.cpp builds (0.04146), and no more answer changes than the band shows. "Ties" are questions where the engine's own top two options differ by less than 0.01; a flip there is not counted as a change. On BoolQ the same probability rule gives **DIFFERENT**, the same rule that gave SAME on our own questions: p95 0.0214 against a limit of 0.01129 (1.2 times the 0.0094 of the two llama.cpp builds), and 3 answer changes against 0 for the two builds. The probabilities of Loom stray further from the reference than those of a second llama.cpp build, most on short questions, without a shift. The answers are not worse by the main check: 366 right against 364. The numbers by length are in [docs/08-limits.md](docs/08-limits.md).

Time to answer one question through the publisher's adapter and the service, 400 questions, one at a time: p50 0.80 s, p95 1.84 s on a shared machine; p50 0.61 s, p95 1.41 s on the production machine while the other jobs on its GPU were idle. The reference run through llama.cpp had p50 1.16 s and p95 2.97 s. In production the service ran for two days on live traffic: 7441 passes, p50 0.79 s, p95 1.68 s, no failed pass.

The details, the setups and the cases that did not fit this table are in [docs/05-verification.md](docs/05-verification.md) and [docs/06-production.md](docs/06-production.md).

## Where to read

| Document | What it answers |
|---|---|
| [docs/01-problem.md](docs/01-problem.md) | What we needed and why the obvious engines did not give it |
| [docs/02-prior-art.md](docs/02-prior-art.md) | What existed: the model, the engines, the Loom starter kit, the work of others we build on |
| [docs/03-attempts.md](docs/03-attempts.md) | What we tried, in order, and what did not work |
| [docs/04-design.md](docs/04-design.md) | What we built and why it has this shape |
| [docs/05-verification.md](docs/05-verification.md) | How we decided that the judge is no worse than llama.cpp, and the numbers |
| [docs/06-production.md](docs/06-production.md) | The service on a real machine: memory, traffic, rollout |
| [docs/07-lessons.md](docs/07-lessons.md) | What we would tell the next person |
| [docs/08-limits.md](docs/08-limits.md) | What does not work, was not tested, or cannot be reproduced from here |
| [docs/diagram.html](docs/diagram.html) | One-page diagram of the pieces (open in a browser) |

## What is in this repository

| Path | What |
|---|---|
| `service/` | `judge_service.py`: an HTTP service with the publisher's request and response format. The prompt and the answer are built by the publisher's own adapter file, imported unchanged; between them one scheduler thread owns the Loom package, packs queued questions into one prefill pass, and reads each question's label logits. Also `GET /v1/models`, `GET /health` and a llama-server-shaped `POST /completion`. `Dockerfile` builds the image; `tests/` has the unit tests. |
| `lab/` | `compare.py`: counts the right answers of an engine, a reference and a second build on the same questions and prints the verdict (not worse), then the probabilities check as a description. `questions/` fetches an open question set (BoolQ) with its right answers; `README.md` there and in `lab/` say how to run the comparison. |
| `build/` | `BUILD.md`: building everything from scratch. `versions.md`: the exact commits, checksums and tool versions. |
| `docs/` | The write-up. |

Not here, by design: Loom itself, the package generator, the host library and the publisher's adapter and weights are other people's code. We pin them to exact commits and checksums (`build/versions.md`), carry our changes as branches of forks, and fetch the adapter at setup time.

## Requirements

- An AMD Strix Halo machine. The service has run on one; other GPUs are untested. Linux with Docker. Tested on Ubuntu 26.04, kernel 7.0.0-44, Docker 29.10.1, kernel parameters `amdgpu.gttsize=122880 ttm.pages_limit=31457280 amd_iommu=off init_on_alloc=0`.
- `/dev/kfd` and `/dev/dri` passed to the container. Whether `seccomp=unconfined` is needed was not tested; the run in `build/BUILD.md` uses it.
- About 9 GiB of GPU memory for the service at four rows; the service is started with a 16 GB budget, which is a ceiling for the check at open time, not the footprint.
- The service runs at the stock 8 MiB locked-memory limit; no `ulimit -l` change.
- About 7 GB of disk for the weights, 0.6 GB for the source clones and 0.2 GB for the build tree.
- On the host: `git`, `curl`, `uv` (for the tests and the lab) and `jq` (for the lab); no `pip` is needed, the build runs its Python in containers. Details in `build/BUILD.md`, step 0.

## Quick start

Build everything first ([build/BUILD.md](build/BUILD.md)); then:

```
docker build -t t-decision-loom service/
docker run -d --name judge-loom -p 8020:8020 \
  --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  -e LD_LIBRARY_PATH=/lib-loom \
  -v $PWD/lib:/lib-loom:ro -v $PWD/pkg:/pkg:ro -v $PWD/model:/model:ro -v $PWD/model:/w/model:ro \
  t-decision-loom \
  --lib /lib-loom/libloom_text_embed.so --package /pkg \
  --adapter /model/src/tdecision_adapter.py --tokenizer /model/tokenizer \
  --rows 4 --memory-bytes 16000000000 --alias T-Decision-1 --port 8020

curl -s localhost:8020/health
```

Questions shorter than 64 tokens after the prompt is rendered are refused, and so are questions longer than the pass (6144 tokens in this package): the mask needs the whole question in one pass.

## Tests

Unit tests of the service run without a GPU. They need the publisher's adapter and tokenizer, which `build/fetch_model.sh` fetches (see `build/BUILD.md`):

```
TDECISION_MODEL_DIR=$PWD/model uv run --no-project --with pytest --with numpy \
  --with transformers==5.27.0 --with tokenizers==0.23.3 --with httpx --with jinja2 pytest service/tests
```

## License

The code in this repository is under the [MIT license](LICENSE). The model weights, `tdecision_adapter.py` and the tokenizer belong to their publisher; the model card says Apache-2.0, and the adapter file carries no license header of its own. Loom components keep their own licenses: `hrx-system` Apache-2.0, `loom-skills` and `loom-gufo-extension` MIT.
