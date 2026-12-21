# Building from scratch

Exact commits, checksums and tool versions are in [versions.md](versions.md). Run everything from the root of this
repository. Steps 1 to 5 build; step 6 starts the service; step 7 checks it.

The package command in step 4 was checked by rebuilding the production package from it: every file came out
byte-identical except one comment line, see step 4. The version of the `gguf` Python package was not written down when the
production package was built.

## 0. The machine

An AMD Strix Halo machine with Linux, Docker, `/dev/kfd` and `/dev/dri`; about 7 GB of disk for the weights, 0.6 GB for the
three source clones and 0.2 GB for the build tree (171 MB measured). Kernel parameters of the machine we used are in the README.

On the host: `bash`, `git`, `curl`, `sha256sum` and Docker for the build and the start. `uv` ([install](https://docs.astral.sh/uv/))
for the unit tests below and for the lab; `jq` for the lab. The host needs no `pip`: every Python step of the build runs
inside a container, and a distribution's own Python is usually externally managed, so `python3 -m pip` fails on it.

## 1. The publisher's files

```
build/fetch_model.sh model
```

Fetches the GGUF (6.9 GB), the adapter and the tokenizer at the pinned revision into `model/` and checks every sha256;
it stops on the first mismatch. `SKIP_GGUF=1` leaves the weights out, which is enough for the unit tests.

## 2. The sources

```
git clone https://github.com/ROCm/hrx-system src/hrx-system && git -C src/hrx-system checkout e2c41a720363911c04606ce0f4417e2d55630352
```

The library (`loom-embed`) and the package generator (`loom-skills`) come from our forks. The library branch holds the
library at its root, so it is cloned straight into `src/loom-embed`:

```
git clone https://github.com/hurt-ai/loom-gufo-extension src/loom-embed && \
  git -C src/loom-embed checkout 048dc0ac9c1ed76fc4b3b86b8e1091b6d8665b93      # branch judge/multi-row-prefill
git clone https://github.com/hurt-ai/loom-skills src/loom-skills && \
  git -C src/loom-skills checkout 1a3115a5f9bc548af3202db5b1b20095bce70d11     # branch judge/qwen35-bidirectional
```

The forks are published together with this repository. Both commits are on the branches named in the comments; if a
checkout says the commit is unknown, fetch the branch first (`git fetch origin judge/multi-row-prefill`, respectively
`judge/qwen35-bidirectional`). The table in `versions.md` says what each branch changes against its upstream.

## 3. The library

```
docker build -f build/Dockerfile.builder -t loom-builder:1 build/
mkdir -p lib build-tree
docker run --rm \
  -v $PWD/src/hrx-system:/src -v $PWD/src/loom-embed:/embed:ro -v $PWD/build-tree:/build \
  -v $PWD/build/build-library.sh:/build-library.sh:ro loom-builder:1 /build-library.sh
cp build-tree/libloom_text_embed.so lib/
```

The script runs CMake and Ninja with `nice -n 15 -j12`; lower `-j` on a small machine. It ends with `BUILD-OK`. Running
the library needs glibc 2.38 or newer, which is why the service image is Ubuntu 26.04.

## 4. The package

```
docker run --rm -v $PWD:/w -w /w/src/loom-skills/skills/loom-port-llm/starter python:3.12-slim sh -c '
  pip install -q "hrx-loom[hf]==0.3.0" gguf numpy tokenizers requests jinja2 fastapi uvicorn httpx pillow openai &&
  python inspect_gguf.py /w/model/T-Decision-1-9B-Q4_K_M.gguf /w/cfg.json &&
  python build.py /w/cfg.json /w/pkg --tokenizer /w/model/tokenizer/tokenizer.json \
    --context 6144 --prefill 6144 --pool 8192 --rows 4 --model-id t-tech/T-Decision-1-9B'
```

The package list is the one the starter's own installer sets up (`skills/loom-setup/scripts/install_loom.sh` in
`loom-skills`); with `hrx-loom` and `gguf` alone, `inspect_gguf.py` stops on a missing `jinja2`. Every other flag of
`build.py` stays at its default: speculative decoding resolves to off, the memory budget to 15.4 GiB. The build ends with

```
context 6144 tokens (native 262144), KV pool 8192 positions = 0.2 GiB, weights 6.4 GiB, workspace 5.4 GiB, recurrent state 50.2 MiB per row
serve with --memory_bytes=14000000000
```

`inspect_gguf.py` sets `non_causal` from the GGUF's `attention.causal = false` and detects the fused tensors. `build.py`
writes `pkg/` (`model.json`, `weights.loom`, `program/*.loom`, `parameter/<gguf>` as a symlink to the path given).

Rebuilt this way on the starter commit above, the package matched the production package file by file (sha256 of all
eleven files): the only difference is line 5 of `program/llm.loom`, a comment naming the config file it was generated
from.

Check the package without a GPU. `loom-opt` comes with the `hrx-loom` wheel, so run it in the same kind of container,
with `$PWD` at `/w` so that the symlink `pkg/parameter/<gguf>` resolves:

```
docker run --rm -v $PWD:/w -w /w python:3.12-slim sh -c '
  pip install -q "hrx-loom[hf]==0.3.0" &&
  for p in control llm prepare service storage; do
    loom-opt pkg/program/$p.loom --pass=canonicalize >/dev/null || { echo "FAIL $p"; exit 1; }
    echo "ok $p"
  done'
```

It lists every undefined symbol at once. `ok` on all five programs and exit status 0 is the check; a package built without
the fused-tensor and BF16 changes fails it.

## 5. The service image

```
docker build -t t-decision-loom service/
```

## 6. Start

```
docker run -d --name judge-loom -p 8020:8020 \
  --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  -e LD_LIBRARY_PATH=/lib-loom \
  -v $PWD/lib:/lib-loom:ro -v $PWD/pkg:/pkg:ro -v $PWD/model:/model:ro -v $PWD/model:/w/model:ro \
  t-decision-loom \
  --lib /lib-loom/libloom_text_embed.so --package /pkg \
  --adapter /model/src/tdecision_adapter.py --tokenizer /model/tokenizer \
  --rows 4 --memory-bytes 16000000000 --alias T-Decision-1 --port 8020
```

The weights are mounted twice: at `/model` for the adapter and the tokenizer, and at `/w/model`, because step 4 built
the package with `$PWD` mounted at `/w`, so the package's `parameter/` symlink points at `/w/model/T-Decision-1-9B-Q4_K_M.gguf`.
The library is therefore mounted elsewhere (`/lib-loom`). If you build the package with another mount, mount `model/`
at the path `readlink pkg/parameter/*.gguf` prints. `--alias` must match the model name the caller asks for.

## 7. Check

```
curl -s localhost:8020/health                     # {"status": "ok"}
curl -s localhost:8020/v1/models                  # the alias, and meta.n_vocab
curl -s localhost:8020/v1/systemone -H 'content-type: application/json' -d '{
  "state": "<a context of at least a few hundred characters>",
  "questions": {"q": {"type": "noul", "instructions": "<a yes/no question about it>"}}}'
```

The answer holds `answers.q.noul`, the probability of "yes". A question shorter than 64 tokens after rendering gets
HTTP 400, and one longer than 6144 tokens gets 413. For the correctness check against a reference engine, see
[../lab/questions/README.md](../lab/questions/README.md).

## Unit tests

```
SKIP_GGUF=1 build/fetch_model.sh model
TDECISION_MODEL_DIR=$PWD/model uv run --no-project --with pytest --with numpy \
  --with transformers==5.27.0 --with tokenizers==0.23.3 --with httpx --with jinja2 pytest service/tests lab/tests
```

The download script has one more check, apart from the unit tests because it fetches a small file from the publisher
(network needed):

```
TDECISION_MODEL_DIR=$PWD/model uv run --no-project --with pytest pytest build/tests
```
