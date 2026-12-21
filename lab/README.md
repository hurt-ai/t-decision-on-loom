# Checking that an engine answers no worse

`compare.py` decides whether an engine (here: the Loom service) answers questions of known answer no worse than a
reference engine (llama.cpp on the same GGUF). The rule and its numbers are in
[docs/05-verification.md](../docs/05-verification.md); the code is `compare.py`. This page is how to run it on a
question set you can get yourself.

You need three sets of answers to the same questions, and the right answers to them:

| File | Engine | Why |
|---|---|---|
| `reference.jsonl` | llama.cpp, build A: the Vulkan (RADV) build | the answers to match |
| `band.jsonl` | llama.cpp, build B: the ROCm build | how far two correct engines differ from each other: the yardstick |
| `engine.jsonl` | the Loom service | the engine under test |

Build A is the reference and build B is the band; swapping them changes the allowance. Write down the `--version` line of
both (step 2): the band is a property of that pair of builds, and the verdict is only comparable with the same pair.

## 0. What the host needs

Docker, `curl`, `jq` (the `ask` function below is built on it) and [`uv`](https://docs.astral.sh/uv/). The host needs no
`pip` and no `llama-server`: on a current Ubuntu `python3 -m pip` and `python3 -m venv` usually fail (PEP 668, no
`ensurepip`), so the adapter gets its own environment from `uv`, and `llama-server` runs from a Docker image.

**Run the reference server and the Loom service one after the other, not side by side, when memory is tight.** On our
machine the Loom service took about 8 GB (started with a 16 GB budget) and the reference server, at the context size
the publisher's options name, about 19 GB; next to another service that was enough for the kernel to kill that service.
Step 2 gives the context size that fits the question set.

## 1. Questions

```
python3 lab/questions/fetch_boolq.py          # 400 BoolQ questions -> lab/questions/questions.jsonl
                                              # their right answers  -> lab/questions/labels.jsonl
```

See [questions/README.md](questions/README.md) for what it writes, and for the source and license of the data.

## 2. Reference answers: llama.cpp

Run `llama-server` from a llama.cpp image on the same GGUF the service uses, with the publisher's options (`model/` is
what `build/fetch_model.sh model` fetches). Each question must fit one micro-batch and prompt reuse must be off, or the
bidirectional attention is lost. The two builds:

| Role | llama.cpp | How to get its `llama-server` |
|---|---|---|
| reference (A), Vulkan | build 13150, commit `0bc838c75ca2daedab8791077f954a0b8eff0c15` (tag `b13150` of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) | the official image `ghcr.io/ggml-org/llama.cpp:server-vulkan-b13151`, or build the tag yourself (below) |
| band (B), ROCm | build 13753, commit `0d74e79f9a7c06806e15ae029ca9e3b841b21031` of [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp) (a fork of llama.cpp for Strix Halo, not in ggml-org) | the image `kyuz0/amd-strix-halo-toolboxes@sha256:14b4b54669e4296223c233cc3f8a77a12e0ca4f133ea125a1091f67d2eb886e0` |

**Reference, Vulkan.** The official registry has no image tagged `b13150`; `server-vulkan-b13151` is the next build, and
the only commit between the two touches the SYCL backend alone (`ggml/src/ggml-sycl/ggml-sycl.cpp`), so the Vulkan code is
the same. `docker run --rm ghcr.io/ggml-org/llama.cpp:server-vulkan-b13151 --version` prints
`1.1.1-dev (build 13151, commit f7c9e791e)`. The image's entry point is `llama-server`, and it brings the Mesa RADV
Vulkan driver. We ran the reference on build 13150 and did not compare the official image's numbers with it. To get build
13150 itself (not run by us as written here):

```
git clone --branch b13150 --depth 1 https://github.com/ggml-org/llama.cpp
docker build --target server -f llama.cpp/.devops/vulkan.Dockerfile -t llama-vulkan-b13150 llama.cpp
```

**Band, ROCm.** The tag `kyuz0/amd-strix-halo-toolboxes:rocm-10.0-strix-llama` moves whenever the fork's `master` moves,
so the digest above is what pins it. That image holds build 13753 (`/opt/strix/versions.txt` in it reads
`llama_cpp=0d74e79f9 (master)` and `rocm_systems=5bdc7e255d`; `/usr/local/bin/llama-server --version` prints
`1.0.0-dev (build 13753, commit 0d74e79f9)`). It runs a custom ROCm runtime that is built into the image; the recipe is
`toolboxes/Dockerfile.rocm-10.0-strix-llama` in [kyuz0/amd-strix-halo-toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes)
(40 to 60 minutes) and its revisions are not pinned there, so the digest is the only exact way we found. If the digest is
gone from the registry, any other llama.cpp build on a different backend gives a band, with other numbers.

**The context must fit the longest question, not more.** `--ctx-size`, `--batch-size` and `--ubatch-size` are one number:
the longest rendered prompt of your question set plus a few tokens. On the 400 BoolQ questions the longest prompt, as
the adapter renders it, is 766 tokens (shortest 73, median 173), so 1024 is enough. Count your own set the same way if
you change `--limit` or `--min-chars`. A larger context is memory for nothing: at 32768 the server took about 19 GB on
our machine and left too little for any other service next to it.

```
FLAGS="--model /model/T-Decision-1-9B-Q4_K_M.gguf --alias T-Decision-1 --host 127.0.0.1 --port 30000
  --ctx-size 1024 --batch-size 1024 --ubatch-size 1024 --parallel 1
  --no-cache-prompt --no-context-shift --n-gpu-layers 999 --flash-attn on"
docker run -d --name llama-ref --network host --device /dev/kfd --device /dev/dri \
  -v $PWD/model:/model:ro ghcr.io/ggml-org/llama.cpp:server-vulkan-b13151 $FLAGS
```

`--network host` is what makes port 30000 reachable from the host (`--host 127.0.0.1` inside a container would not be).
`GET http://127.0.0.1:30000/health` answers 200 when the weights are loaded, about 15 s after `docker run`.

Put the publisher's adapter in front of it. Do the same in front of every engine, so that all of them are given the same
token ids (the adapter renders the prompt). The adapter needs `jinja2` as well as the three packages it imports: without
it the adapter starts and then answers every question with HTTP 500. The versions are those of the service image. The
tokenizer path is `model/tokenizer`, the directory that holds `new256-profile.json`, not `model`:

```
uv venv .venv-adapter
uv pip install --python .venv-adapter/bin/python httpx aiohttp jinja2 transformers==5.27.0 tokenizers==0.23.3
.venv-adapter/bin/python model/src/tdecision_adapter.py --backend llama --url http://127.0.0.1:30000 \
  --model-path model/tokenizer --port 8000
```

Ask every case and write the answers as `{"n": ..., "probabilities": {...}}`, the form `compare.py` reads (for a yes/no
question, `noul` is the probability of "true"):

```
ask() {   # ask ADAPTER_URL < questions.jsonl > answers.jsonl
  while IFS= read -r line; do
    n=$(jq '.n' <<<"$line")
    jq -c 'del(.n)' <<<"$line" | curl -s "$1/v1/systemone" -H 'content-type: application/json' -d @- |
      jq -c --argjson n "$n" '{n: $n, probabilities: {true: .answers.q.noul, false: (1 - .answers.q.noul)}}'
  done
}
ask http://127.0.0.1:8000 < lab/questions/questions.jsonl > reference.jsonl
```

Stop the adapter and the server (`docker rm -f llama-ref`), start the ROCm one with the same `$FLAGS`, put the adapter in
front of it the same way, and repeat for `band.jsonl`:

```
docker run -d --name llama-band --network host --device /dev/kfd --device /dev/dri \
  -v $PWD/model:/model:ro \
  kyuz0/amd-strix-halo-toolboxes@sha256:14b4b54669e4296223c233cc3f8a77a12e0ca4f133ea125a1091f67d2eb886e0 \
  /usr/local/bin/llama-server $FLAGS
```
A case the engine refuses (a prompt under 64 tokens after rendering gives HTTP 400) makes `ask` write an error instead of
a line: drop that case from all three files, or rebuild the questions with a larger `--min-chars`. `compare.py` stops
unless the three files hold the same cases.

## 3. Loom answers

Start the service as in [build/BUILD.md](../build/BUILD.md), step 6, put the adapter in front of it the same way and ask:

```
.venv-adapter/bin/python model/src/tdecision_adapter.py --backend llama --url http://127.0.0.1:8020 \
  --model-path model/tokenizer --port 8001
ask http://127.0.0.1:8001 < lab/questions/questions.jsonl > engine.jsonl
```

The service's own `POST /v1/systemone` gives the same numbers byte for byte (docs/05), so asking it directly also works.

## 4. Compare

```
python3 lab/compare.py engine.jsonl reference.jsonl --band band.jsonl --labels lab/questions/labels.jsonl
```

It counts the right answers of each of the three files, prints them, and ends with `verdict: NOT WORSE` (exit status 0)
or `verdict: WORSE` (exit status 1). An engine answers "yes" when its probability of `true` is above 0.5.

**What counts as "not worse"** (docs/05-verification.md): the engine's right answers are at least the reference's, less
the gap between the reference's and the band's right answers. The two llama.cpp builds are both correct, so their gap is
how far the count moves from numerics alone. On our run: 364 and 364 (gap 0), Loom 366.

The probabilities are printed after the verdict, as a description, and do not decide the exit status. Without `--labels`
(a question set whose answers you do not know) they decide it, by the older rule:

**What counts as "answers the same"** (docs/05-verification.md): for each question the difference is the largest absolute
difference over the options between the engine's probability and the reference's. The engine answers the same when
both hold:

- the p95 of that difference (nearest rank) is at most 1.2 times the band's p95;
- its answer changes (the top option differs from the reference's) are at most the band's. A change where the engine's
  own lead over its second option is under 0.01 is a tie, counted apart: summation order decides there, not the model.

The threshold is therefore not a fixed number: it is the band measured on your set. On our own 400 questions the band
was p95 0.0345 and 4 changes, so the bar was 0.04146 and 4. A band measured on a different set gives a different bar,
which is the point.
