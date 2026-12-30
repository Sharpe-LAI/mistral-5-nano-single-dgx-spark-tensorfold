# Mistral 5 Nano on one DGX Spark / GX10 with TensorFold

Serve the official **Mistral 5 Nano** open-weight checkpoint
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on a single NVIDIA DGX Spark / GX10
(GB10, SM12.1, 128 GB unified memory) with the dedicated TensorFold NemoChonk CUDA server.

This repository is an all-in-one recipe: Docker build, Hugging Face download, model
configuration, start/stop/status scripts, an OpenAI-compatible API, offline bundling, and
validation. Model weights are downloaded at runtime and are never stored in Git.

> **Compatibility note.** Mistral's model card recommends Mistral's vLLM fork. This recipe
> instead uses TensorFold's dedicated `tensorfold-nemochonk` source build at the pinned
> commit below — a community integration, not an official Mistral or NVIDIA support
> statement. The default single-stream configuration uses the checkpoint's built-in
> MTP head with the [GB10 Tree-MTP profile](#gb10-tree-mtp). DFlash2 is experimental.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [GB10 Tree-MTP](#gb10-tree-mtp)
- [Uninstall](#uninstall)
- [Configuration](#configuration)
- [Memory fit check](#memory-fit-check)
- [Start arguments](#start-arguments)
- [API access](#api-access)
- [Offline workflow](#offline-workflow)
- [Benchmarking](#benchmarking)
- [Measured results](#measured-results)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)
- [Versioning](#versioning)
- [Licenses](#licenses)

## Requirements

- One DGX Spark / GX10 with GB10 / SM12.1 and 128 GB unified memory.
- Linux on aarch64, Docker, and the NVIDIA Container Toolkit / runtime.
- An NVIDIA driver supported by the pinned TensorFold release (R580 or newer).
- ~80 GB free disk for the checkpoint, plus space for the Docker image.
- Network access to Hugging Face and the pinned build dependencies on the first run.

## Quick start

```bash
# Optional: print the exact command without building, downloading, or starting.
DRY_RUN=1 ./start.sh

# First run: build the image, download the checkpoint, start, and smoke-test.
./start.sh

# Later operations.
./status.sh
./start.sh restart
./stop.sh
```

- The API listens on `0.0.0.0:18300` and is reachable at `http://<spark-address>:18300/v1`
  **when an API key is supplied**. The local health check uses `http://127.0.0.1:18300`.
- The first build is slow because it compiles the SM12.1 CUDA kernels.
- The checkpoint is approximately **59 GiB** on disk.

## GB10 Tree-MTP

The default `GB10_PROFILE=auto` selects **`bf16-3n-64k-topk`** for one MTP
stream on the pinned SM121 build. It uses three tree nodes, depth three,
a 65,536-token draft shortlist, GPU top-k candidate selection and decode
overlap. The original BF16 and MXFP4 weights stay at their native precision.
CUDA graphs and the 16 GiB prompt cache stay enabled by default.

The server defaults to thinking on with high effort, temperature 1, top-p 1
and top-k 20. Requests can override sampling and thinking. GPU top-k requires
an unmasked single window, temperature 1, top-p 1 and top-k from 1 through 32.
An existing `TOP_K=0` setting still disables this optimization. Set `TOP_K=20`
in your config or override it on the command line.

```bash
# Upgrade an existing server. A compatible benchmark image is reused.
TOP_K=20 ./start.sh restart

# After a sampled request, check the tree settings and GPU verification.
docker logs nemochonk-nano-tf 2>&1 | grep -E 'GB10 (phase4|Tree-MTP|GPU top-k|MXFP8|MoE)'

# Return to the unpatched server.
GB10_PROFILE=stock ./start.sh restart
```

The launcher builds the patched image automatically if needed. It applies the
[overlap patch](patches/gb10-phase2.patch) and [tree patch](patches/gb10-phase4.patch)
in order. Auto mode selects stock for multiple streams, serial or DFlash2
serving, disabled MTP or shortlist, other TensorFold revisions or architectures,
and custom image names without the benchmark suffix. A stock offline bundle
keeps its original image. To use a custom image base with the patches, set
`GB10_PROFILE=bf16-3n-64k-topk` explicitly.

On one GB10 the profile measured **44.56 tok/s for prose and 43.83 tok/s for
Python** in the [phase 7 comparison](https://github.com/Sharpe-LAI/mistral-5-nano-single-dgx-spark-tensorfold/tree/9cc2bbbf5b274c2127419ce724a739120a3e2e54).
Stock MTP measured 37.21 and 35.06 tok/s. These are server decode rates,
taking the lower of two start medians with five 256-token runs per workload.
The median reasoning token count reached 256 in both workloads. These figures
measure generation speed and do not establish answer quality or time to a
complete answer. Even the serial control varied with identical seeds.

## Uninstall

`./uninstall.sh` removes the resources this recipe owns: the container, the Docker image, the
downloaded model weights, and the state/log directories. It only touches resources created by
this recipe — **other Hugging Face models in the same cache are never removed**.

```bash
./uninstall.sh --dry-run   # preview what would be removed (removes nothing)
./uninstall.sh              # asks for confirmation before deleting
./uninstall.sh --yes        # skip the confirmation prompt
```

Options: `--keep-weights` keeps the ~59 GiB download for a later reinstall; `--keep-image`
keeps the Docker image. The CUDA kernel cache and any offline bundle files/directories are left
in place; the script prints their locations for optional manual cleanup.

## Configuration

Edit **`model-config.env`** to change the model and serving settings. It is gitignored
because it can hold an API key. A tracked template lives at `model-config.env.example`.

```bash
cp model-config.env.example model-config.env
# edit model-config.env, then:
./start.sh restart
```

**Precedence** (highest to lowest):

1. Environment variables, e.g. `PORT=19000 ./start.sh`.
2. `model-config.env` in the repository (or `.env` as a legacy fallback).
3. Built-in defaults in `scripts/config.sh`.

Select another file explicitly with `MODEL_CONFIG=/path/to/file ./start.sh`.

Set `CYBER=1` to use the [Cyber checkpoint](https://huggingface.co/sharpe-nl/NemoChonk-Nano-95B-A7B-Preview-Cyber)
instead of the official default. `CYBER=0` (the default) keeps the standard model.
The Cyber checkpoint follows `main` unless `MODEL_REVISION` is set explicitly; its
model card contains the applicable license and usage notes.

### Defaults

| Setting | Default | Notes |
|---|---|---|
| `MODEL_ID` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Official Mistral 5 Nano checkpoint. |
| `MODEL_REVISION` | `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Pinned snapshot; empty follows cached `main`. |
| `CYBER` | `0` | `1` selects `sharpe-nl/NemoChonk-Nano-95B-A7B-Preview-Cyber` instead of the official checkpoint. |
| `DRAFTS` | `mtp` | `mtp` built-in MTP · `0` none · `dflash2` experimental external drafter. |
| `GB10_PROFILE` | `auto` | Select `bf16-3n-64k-topk` when compatible, or set `stock` to opt out. |
| `DRAFTER_ID` | `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` | Only used with `DRAFTS=dflash2`. |
| `DRAFTER_REVISION` | `58774b4a72a121a0ed1dfdb33de1504649b11a3f` | Pinned DFlash2 snapshot. |
| `HOST` | `0.0.0.0` | Non-loopback bind requires an API key; use `127.0.0.1` for local-only. |
| `PORT` | `18300` | HTTP API port. |
| `SERVED_NAME` | `nemochonk-nano-95b` | Model id advertised by the API. |
| `CONTEXT` | `1048576` | Prompt+reply window, 1–1048576; lower to save memory. |
| `PARALLEL` | `1` | Concurrent streams, 1–8; more streams use more memory. |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB. |
| `MAX_TOKENS` | `32768` | Default completion limit; requests may override. |
| `TEMPERATURE` | `1.0` | Default sampling temperature; `0` is greedy. |
| `TOP_P` | `1.0` | Default nucleus sampling. |
| `TOP_K` | `20` with Tree-MTP, `0` with stock | Set `0` to disable top-k. |
| `TENSORFOLD_API_KEY` | empty | Empty generates a key on first real start. |
| `API_KEY_FILE` | `$HOME/.local/state/nemochonk-nano-tf/api_key` | Generated key file, mode `600`. |
| `AUTO_GENERATE_API_KEY` | `1` | `1` generates a key for non-loopback binds. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold. |
| `HF_HUB_OFFLINE` | `0` | `1` forces offline and blocks repair. |
| `HF_TOKEN` | unset | Optional; a warning is shown if absent. |
| `TF_NEMOCHONK_GRAPHS` | `1` | CUDA graph capture. |
| `TF_NEMOCHONK_SHORTLIST` | `1` | Draft shortlist. |
| `TF_NEMOCHONK_MTP` | `1` | Built-in MTP path. |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout (seconds). |
| `STOP_TIMEOUT` | `30` | Graceful stop timeout (seconds). |
| `FOREGROUND` | `0` | `1` follows logs and exits with the server. |
| `DRY_RUN` | `0` | `1` prints the Docker command only. |
| `PREPARE` | `auto` | `0` skips preparation; otherwise runs it. |
| `MEM_CHECK` | `1` | `1` runs the host memory preflight. |
| `MEM_NEED_GIB` | `90` | Estimated host memory needed by the preflight. |
| `HF_CACHE` | `$HOME/.cache/huggingface` | HF cache mounted read-only into the container. |
| `KERNEL_CACHE` | `$HOME/.cache/tensorfold-nemochonk` | CUDA kernel cache mounted at `/cache`. |
| `STATE_DIR` | `$HOME/.local/state/nemochonk-nano-tf` | Locks, generated key, runtime state. |
| `LOG_DIR` | `$HOME/.cache/tensorfold-nemochonk/logs` | Archived container logs. |
| `CONTAINER_NAME` | `nemochonk-nano-tf` | Docker container name. |
| `IMAGE` | `tensorfold-nemochonk:main-dcb3079-sm121-gb10-p4-v1` | Stock omits the `-gb10-p4-v1` suffix. |
| `TF_REF` / `TF_SM` | `dcb30798…` / `121` | Pinned TensorFold commit and CUDA arch. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA base image for the build. |

The full window plus one stream is the requested default. If the Spark runs out of memory,
lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an unfitting
configuration safe — see [Memory fit check](#memory-fit-check).

## Memory fit check

`scripts/check_memory.py` sweeps context window against concurrency (x1–x4 by default) and marks
each configuration with a green check (fits) or a red cross (does not fit), then recommends the
largest context that fits at the lowest concurrency. Because the KV cache scales with
context × parallel, the report shows how the largest usable context shrinks as concurrency rises.
It also sweeps the prompt-cache budget (8 GiB and 32 GiB around the 16 GiB default) at a fixed
context/concurrency, since the KV cache and prompt cache compete for the same memory. The
recommendation always stays on the default cache budget.
The estimate separates weights, KV cache, prompt cache, drafter, runtime overhead, and system
reserve.

```bash
python3 scripts/check_memory.py                 # interactive; offers to write model-config.env
python3 scripts/check_memory.py --no-prompt     # report only
python3 scripts/check_memory.py --target-gb 100 # check a different capacity
python3 scripts/check_memory.py --json          # machine-readable output
```

When a configuration is recommended, the script offers to write it to `model-config.env`
(`CONTEXT`, `PARALLEL`, `PROMPT_CACHE_GIB`, `DRAFTS`). If that file already exists, the script
reads it and asks per setting — "Replace `CONTEXT=<existing>` with `CONTEXT=<recommended>`?" —
updating only the settings you accept and preserving comments and every other line. Use
`--write` to apply the four settings to an existing file without asking, or `--config-path` to
choose a different file.

`./start.sh` runs unattended and leaves configuration files untouched.
Run `python3 scripts/check_memory.py` separately to choose memory settings.

## Start arguments

Extra arguments are forwarded to `tensorfold-nemochonk serve` after the defaults, so later
values win:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # disable speculative drafting
DRAFTS=dflash2 ./start.sh restart           # experimental external DFlash2 drafter
CYBER=1 ./start.sh restart                  # use the Cyber checkpoint
FOREGROUND=1 ./start.sh                     # follow logs in the foreground
DRY_RUN=1 ./start.sh --context 65536        # print the Docker command only
```

## API access

For the default `HOST=0.0.0.0` a key is mandatory. If `TENSORFOLD_API_KEY` is empty, the
first real `./start.sh` generates a random key (Python `secrets`) and stores it in
`API_KEY_FILE` with mode `600`; the script never prints it. You can instead set a strong key
directly in `model-config.env` or the environment.

Clients send the key as a bearer token:

```bash
curl -s http://127.0.0.1:18300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{
    "model": "nemochonk-nano-95b",
    "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

For an OpenAI client use `base_url=http://<spark-address>:18300/v1`, model id
`nemochonk-nano-95b`, and the same bearer key. For local-only access set `HOST=127.0.0.1`
in `model-config.env` and restart.

### Docker preparation separately

```bash
scripts/prepare.sh                 # build image and download weights
scripts/prepare.sh --image-only    # build only
scripts/prepare.sh --download-only # download only
scripts/prepare.sh --rebuild       # force an image rebuild
scripts/prepare.sh --cache-dir /path/to/cache   # use a non-default HF cache
```

The Dockerfile uses `nvcr.io/nvidia/pytorch:26.07-py3` and builds `tensorfold-nemochonk`
from TensorFold commit `dcb30798b53d3b49da5f5bf829f9460ad80c9dcc` with Zig 0.17.0 and
`nvcc` for SM12.1. The grammar library and notices come from the SHA-256-verified official
TensorFold v1.4.7 linux-aarch64 release. The image contains no model weights.

If no Hugging Face token is configured, `prepare.sh` warns before downloading. For faster
or less rate-limited downloads:

```bash
export HF_TOKEN=hf_your_token
# or: hf auth login
```

## Offline workflow

Use this when the target Spark has no internet access. Two steps: build one compressed
bundle on an online machine, then apply it on the offline device. The bundle contains only
the required HF `blobs`, `snapshots`, and `refs`, plus `image.tar` and `bundle.json`, using
gzip level 9 and excluding unnecessary cache metadata.

### Step 1 — Build the bundle (online machine)

```bash
scripts/prepare-offline.sh --output /path/mistral-5-nano-offline.tar.gz
```

- The HF cache defaults to `./.offline-cache` in the invocation directory (not your home
  directory). Override with `--cache-dir /path/to/cache` (alias `--model-cache`).
- By default it downloads/repairs weights and builds a missing compatible image when Docker
  is available (on Linux; on macOS via Docker Desktop).
- To reuse an existing image archive instead:

  ```bash
  scripts/prepare-offline.sh \
    --image-archive /path/existing-image.tar \
    --output /path/mistral-5-nano-offline.tar.gz
  ```

- `--skip-prepare` skips downloads/builds when the cache is already complete.

### Step 2 — Apply the bundle (offline device)

```bash
scripts/use-offline.sh --bundle /path/mistral-5-nano-offline.tar.gz

# Or only unpack, validate, and load the image:
scripts/use-offline.sh --bundle /path/mistral-5-nano-offline.tar.gz --prepare-only
```

The script safely extracts the bundle, validates every indexed shard, loads `image.tar` only
when needed, verifies image labels, and starts with `HF_HUB_OFFLINE=1 PREPARE=0`. It never
downloads weights, builds the engine, or contacts a registry. Extraction defaults to
`./.offline-bundle` in the invocation directory; reuse it for the same bundle or pass a new
`--work-dir`. The offline device needs Docker with the NVIDIA runtime and enough disk for
the extracted weights and image.

### Platform notes

- **The CUDA image is built automatically** when Docker is available. On Linux this is
  expected to work; on macOS it uses Docker Desktop. Docker Desktop caps its build VM at a
  few GiB, and the CUDA compile can run out of memory there, so `prepare.sh` serializes the
  build on macOS (`-j1`). If it still fails, raise the Docker Desktop memory limit
  (Settings → Resources), or build the image on Linux (e.g. on the Spark) and pass it with
  `--image-archive`, or supply a compatible local image.
- The shell wrappers run in Bash on macOS/Linux and in Git Bash or WSL on Windows. For
  native Windows, use Python 3 and call `scripts/offline_bundle.py create` directly; Docker
  Desktop is needed for `docker save`, or provide `--image-archive`.
- If neither the `hf` CLI nor Python `huggingface_hub` is installed, `prepare.sh` falls back
  to `scripts/hf_download.py`, which uses only the Python standard library for public
  repositories, supports resumable `.part` downloads, and writes the HF cache layout. For
  gated/private repositories install `hf` or `huggingface_hub` and set a token.
- **Progress:** downloads and bundling show an in-place bar (percentage, speed, ETA) on a
  terminal, or periodic lines when redirected to a log. Pass `--quiet` to
  `scripts/hf_download.py` or `scripts/offline_bundle.py create` to suppress it. Ctrl+C is
  safe; rerun to resume from `.part` files.

## Benchmarking

After starting the default single-stream server, run this on the Spark.

```bash
python3 tools/benchmark.py --concurrency 1 --mtp on --skip-prefill --runs 5
```

The benchmark automatically uses the launcher's key on `127.0.0.1`, `localhost`
and `[::1]`. It checks `--api-key`, then `TENSORFOLD_API_KEY` in the environment
or launcher config (`MODEL_CONFIG`, `model-config.env` or legacy `.env`). For
the default LAN bind it then reads `API_KEY_FILE`, normally
`~/.local/state/nemochonk-nano-tf/api_key` or `$STATE_DIR/api_key`.
Use `--api-key ''` to skip authentication. For remote TensorFold servers, set
`TENSORFOLD_API_KEY` in the environment or pass `--api-key`. vLLM credentials
stay separate.

With no arguments the full benchmark requires `PARALLEL=4`. It runs **prose
and Python** decode workloads at concurrency **1, 2, 3, 4** and prefill
at **4K, 8K, 16K, 32K, 64K, 128K**. Decode uses **3 repetitions** (median); prefill uses
**1 repetition**. Sampling is temperature **1**, thinking **on**, **top_k 20**. Headings
identify backend, MTP state, and workload:

```text
Decode (Mistral 5 Nano · tensorfold MTP on, Prose · temp 1 · thinking on · top_k 20)
Decode (Mistral 5 Nano · tensorfold MTP on, Python · temp 1 · thinking on · top_k 20)
```

- `--mtp on|off|both` selects TensorFold modes (the server must have MTP for `on`).
- `--workloads prose python` selects decode workloads (default both). The Python workload is
  a substantial TTL-cache implementation task with tests, typing, persistence, concurrency,
  and enough detail to generate a long completion.
- Prefill runs once per engine/MTP configuration, never once per decode workload.
- Default prefill contexts never exceed 128K; larger values require explicit `--contexts`,
  e.g. `--contexts 262144`.

### Parallel preflight check

Before benchmarking, the script reads the effective `--parallel` from the `nemochonk-nano-tf`
container (falling back to `PARALLEL` in `model-config.env`/`MODEL_CONFIG`). By default it
requires that value to equal the **largest requested concurrency**. For the ×1–×4 report, set
`PARALLEL=4` and restart first; lower levels are valid subsets.

```bash
python3 tools/benchmark.py --concurrency 1 2 3 4   # fail clearly if unsuitable
python3 tools/benchmark.py --allow-larger-parallel  # permit a larger pool
python3 tools/benchmark.py --skip-parallel-check    # skip for a remote server
```

### Optional vLLM comparison

Provide working vLLM endpoints to add a baseline to the same Markdown report. Use separate
endpoints because vLLM MTP is configured server-side, not via the TensorFold request field:

```bash
python3 tools/benchmark.py \
  --url http://127.0.0.1:18300 \
  --model nemochonk-nano-95b \
  --vllm-url 'http://<vllm-mtp-on-address>:8000' \
  --vllm-no-mtp-url 'http://<vllm-mtp-off-address>:8000' \
  --vllm-model nemochonk-nano-95b \
  --runs 3
```

`--vllm-url` must be a working vLLM server **with MTP enabled**; `--vllm-no-mtp-url` **with
MTP disabled**. Use `--vllm-api-key` if required. The script does not start or verify vLLM;
both endpoints must already run the same model with comparable settings. No vLLM installation
is verified in this development environment.

Output is Markdown with columns **Concurrency, Aggregate tok/s, Per-stream tok/s, TTFT** for
decode and **Context, Prefill tok/s, TTFT, Prompt tokens** for prefill. Decode results appear
in separate Prose and Python tables per engine/MTP configuration. Paste new tables under
[Measured results](#measured-results).

Useful options:

```bash
python3 tools/benchmark.py                                        # defaults
python3 tools/benchmark.py --skip-prefill --concurrency 1 2 4     # quick decode-only
python3 tools/benchmark.py --workloads python --skip-prefill      # Python-only decode
python3 tools/benchmark.py --skip-decode --contexts 4096 8192 16384 --prefill-runs 1
python3 tools/benchmark.py --skip-decode --contexts 262144        # explicit large context
python3 tools/benchmark.py --label 'My model' --top-k 20 --no-thinking
```

`--container` changes the container inspected for the preflight check. `--runs N` sets decode
repetitions (default 3, median). `--prefill-runs N` sets prefill repetitions (default 1,
median). `--timeout` sets the per-request timeout. The full default prefill sweep is slow on a
1M-context model. Start with a smaller `--contexts` list.

## Measured results

The historical tables below predate [GB10 Tree-MTP](#gb10-tree-mtp) and the Python
workload. Current runs produce separate prose and Python tables, three decode
repetitions, one prefill repetition and prefill contexts up to 128K by default.

#### Decode (Mistral 5 Nano · tensorfold MTP on, Prose · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 34.5 | 34.5 | 275 ms |
| ×2 | 49.1 | 24.5 | 667 ms |
| ×3 | 56.7 | 18.9 | 874 ms |
| ×4 | 67.4 | 16.9 | 1,061 ms |

#### Prefill (Mistral 5 Nano · tensorfold MTP on)

| Context | Prefill tok/s | TTFT | Prompt tokens |
|---:|---:|---:|---:|
| 4K | 1,603.7 | 7.05 s | 11,308 |
| 8K | 2,376.1 | 9.93 s | 23,596 |
| 16K | 2,219.8 | 21.70 s | 48,172 |
| 32K | 1,736.6 | 56.04 s | 97,324 |
| 64K | 1,152.3 | 169.77 s | 195,628 |
| 128K | 642.1 | 610.84 s | 392,236 |
| 256K | 350.2 | 2242.63 s | 785,452 |

#### Decode (Mistral 5 Nano · tensorfold MTP off, Prose · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 25.8 | 25.8 | 388 ms |
| ×2 | 42.7 | 21.3 | 650 ms |
| ×3 | 56.2 | 18.7 | 981 ms |
| ×4 | 65.7 | 16.4 | 1,509 ms |

#### Prefill (Mistral 5 Nano · tensorfold MTP off)

| Context | Prefill tok/s | TTFT | Prompt tokens |
|---:|---:|---:|---:|
| 4K | 1,485.2 | 7.61 s | 11,308 |
| 8K | 1,420.1 | 16.62 s | 23,596 |
| 16K | 1,274.1 | 37.81 s | 48,172 |
| 32K | 1,111.0 | 87.60 s | 97,324 |
| 64K | 768.9 | 254.42 s | 195,628 |
| 128K | 457.8 | 856.84 s | 392,236 |
| 256K | 254.4 | 3087.76 s | 785,452 |

Both reports used these measurement notes: measured with `tools/benchmark.py`. Aggregate is
total completion tokens divided by wall time; per-stream is aggregate divided by concurrency;
TTFT is the mean time to the first streamed content/reasoning token. Prefill tok/s is prompt
tokens divided by TTFT. Results use the median of `--runs`. If usage is omitted by a
compatible server, whitespace token count is a fallback. TensorFold MTP state is selected per
request; vLLM MTP state must be configured on its endpoint.

## Validation

Offline checks need no Docker, GPU, or model downloads:

```bash
python3 -m unittest discover -s tests -v
```

Against a running server (add `--api-key <your-api-key>` when required):

```bash
python3 tools/smoke.py --url http://127.0.0.1:18300
python3 tools/check.py --url http://127.0.0.1:18300 \
  --model nemochonk-nano-95b --drafted
```

`tools/check.py --drafted` compares greedy output with drafting enabled against
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact output
for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. The benchmark results above were supplied from a target run. This development
environment has no Docker or NVIDIA GPU, so no additional build, download, or serving run is
claimed here.

## Troubleshooting

```bash
docker logs -f nemochonk-nano-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Interrupted download:** run `scripts/prepare.sh` again. It validates every indexed shard,
  resumes missing files, and forces a fresh download only if normal repair is insufficient.
  If `HF_HUB_OFFLINE=1`, set it to `0` first so repair can reach the network.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **API authentication fails:** check `TENSORFOLD_API_KEY` and the generated `API_KEY_FILE`.
- **DFlash2 is slow or fails:** it is experimental; use `DRAFTS=mtp` or `DRAFTS=0` while
  diagnosing the dedicated engine build.

## Versioning

This recipe follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Notable changes
are recorded in [`CHANGELOG.md`](CHANGELOG.md) using the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and each release is tagged
`vX.Y.Z` in git.

## Licenses

The recipe code is provided under the MIT license in `LICENSE`. TensorFold is Apache-2.0; its
license, notices, and third-party notices are copied into the image. The NVIDIA base image and
its software remain under NVIDIA's terms.

The official model and the optional DFlash2 drafter use the **Mistral 5 Ecosystem Open-Weight
License**, not Apache-2.0. Review the model license before use, including its commercial
restrictions. See `NOTICE` and `CREDITS.md` for source links.
