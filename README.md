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
> statement. The default uses the checkpoint's built-in MTP head; the optional external
> DFlash2 route is experimental. See [DFlash2 tuning](#dflash2-tuning) for an optional GB10 experiment.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Uninstall](#uninstall)
- [Configuration](#configuration)
- [DFlash2 tuning](#dflash2-tuning)
- [GB10 phase 2](#gb10-phase-2)
- [GB10 phase 3](#gb10-phase-3)
- [Overnight benchmark](#overnight-benchmark)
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

### Defaults

| Setting | Default | Notes |
|---|---|---|
| `MODEL_ID` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Official Mistral 5 Nano checkpoint. |
| `MODEL_REVISION` | `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Pinned snapshot; empty follows cached `main`. |
| `DRAFTS` | `mtp` | `mtp` built-in MTP · `0` none · `dflash2` experimental external drafter. |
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
| `TOP_K` | `0` | Default top-k; `0` disables it. |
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
| `IMAGE` | `tensorfold-nemochonk:main-dcb3079-sm121` | Docker image name; leave unchanged. |
| `TF_REF` / `TF_SM` | `dcb30798…` / `121` | Pinned TensorFold commit and CUDA arch. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA base image for the build. |

The full window plus one stream is the requested default. If the Spark runs out of memory,
lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an unfitting
configuration safe — see [Memory fit check](#memory-fit-check).

## DFlash2 tuning

The default image runs unmodified TensorFold. The optional `-df2-v1` image
applies [a local patch](patches/df2.patch) to the pinned source. It limits the
DFlash2 candidate tree and optionally halves the drafter vocabulary projection.
The full target head and model precision stay unchanged. Shorter trees may save
verification time but can also reduce accepted tokens per round. Performance
and parity on GB10 still need hardware testing.

On an idle Spark with DFlash2 already installed, run the comparison below.
It builds the experimental image first, restarts the server four times,
checks one greedy reply against serial decoding for each profile and ends
on stock DFlash2 if successful. An interrupted run may leave a test profile
running. The rollback command below also works after an interruption.

```bash
./scripts/compare-df2.sh | tee df2-results.log
```

Each profile uses a warm-up and five runs per workload at concurrency one,
temperature 1, top_k 20, thinking off and a 256-token limit. The report
uses per-request differences in TensorFold /metrics after warm-up. It rejects
overlapping completed requests. Compare median server decode tok/s for each
workload alongside tokens and milliseconds per round. A lower acceptance
percentage alone does not establish a regression. The greedy check is a smoke
test and cannot establish general output equivalence.

To run just one experiment or revert to the unmodified image:

```bash
DF2_TUNE=1 DRAFTS=dflash2 TF_NEMOCHONK_DF2_MAX_NODES=3 TF_NEMOCHONK_DF2_SHORTLIST_VOCAB=32768 ./start.sh restart
DF2_TUNE=0 DRAFTS=dflash2 ./start.sh restart
```

The experimental image accepts 1–15 nodes and 32768 or 65536 shortlist
entries. Keep `TF_NEMOCHONK_SHORTLIST=1` for the shortlist comparison.
Check startup logs for `max_nodes` and `shortlist=true/32768`.

## GB10 phase 2

The [phase 2 patch](patches/gb10-phase2.patch) is an opt-in experiment for
TensorFold `dcb3079`. The launcher adds `-gb10-p2-v1` to the image tag, so
the original image stays available. It works with MTP and DFlash2.
No GB10 performance or model-quality result is claimed here.

| Setting | Default in the phase 2 image via start.sh | What changes |
|---|---|---|
| `GB10_PHASE2` | `0` globally | Set to `1` to build and use the patched image. |
| `TF_NEMOCHONK_SPARSE_W2` | `1` | Skip MXFP4 W2 loads for all-zero groups of 32 BF16 activations on single-row expert tiles, including single-row tails in verification. Multi-row tiles retain the dense path. |
| `TF_NEMOCHONK_DECODE_OVERLAP` | `1` | Extend TensorFold's existing event-synchronized mixer and routed MoE streams to decode and verification. |
| `TF_NEMOCHONK_MX8_GDP` | `0` | Pack GDP input and output projections as MXFP8. |
| `TF_NEMOCHONK_MX8_TRUNK` | `0` | Pack eligible DSA, dense FFN, shared expert and MoE up projections as MXFP8. |
| `TF_NEMOCHONK_MX8_HEAD` | `0` | Pack both output head halves as MXFP8. The draft shortlist inherits the rounded values. |

**MXFP8 is lossy.** The loader converts weights in GPU memory. The checkpoint
on disk stays unchanged. Each 32-weight group uses E4M3 values and one
E8M0 scale. Existing projection kernels unpack these weights for computation,
including prefill. This tests lower weight traffic and does not add native
FP8 matrix multiplication. The router and its fused down projection retain
their original precision. The routed experts retain the model's MXFP4 format.
Test quality on representative prompts before using MXFP8 in production.

On an idle Spark, choose one comparison. Both commands build the image before
the first restart and finish on stock DFlash2 if successful. For MTP instead,
prefix the command with `DRAFTS=mtp`. The script disables phase 1 tuning and
uses a single stream. Set `RUNS=3` for a shorter test.

```bash
# Five restarts. Control, sparse W2, overlap, both, stock.
./scripts/compare-phase2.sh | tee phase2.log

# Nine restarts. Also test each lossy option and all five switches together.
./scripts/compare-phase2.sh --mx8 | tee phase2-mx8.log
```

The greedy check compares drafted and serial output **within each profile**.
It does not compare the quantized model to the original. The script stops on
a failed check. Compare median server decode tok/s for prose and Python
separately, along with ms/round and tokens/round. Smaller trees or faster
rounds can also reduce tokens/round. Sparse tests may slow down if very few
groups are fully zero. Check the configured switches in the startup log.

```bash
# One experimental configuration with original precision
GB10_PHASE2=1 DRAFTS=dflash2 ./start.sh restart
docker logs nemochonk-nano-tf 2>&1 | grep -E 'GB10 (MXFP8|MoE)'

# Return to the unmodified DFlash2 server after a test or interruption
GB10_PHASE2=0 DF2_TUNE=0 DRAFTS=dflash2 ./start.sh restart
```

If you saved enabled phase 2 switches in your configuration, remove them
before reverting. A phase 2 switch set to 1 requires the patched image.

## GB10 phase 3

Use an idle DGX Spark for this experiment. Run the following in Bash from
the repository root. No configuration wizard or manual rebuild is needed.

```bash
set -o pipefail
./scripts/compare-phase3.sh | tee phase3.log
```

The script builds a separate `-gb10-p3-v1` image and runs a GPU check
before restarting the server. It compares GDP, routed W1 and routed W2
against CPU results for 1–16 rows. A failed GPU check stops the experiment
with the current service still running. Once the check passes, expect five
restarts on a single stream with DFlash2. Set `DRAFTS=mtp` in the command
environment to use the built-in drafter throughout instead.

| Profile | GDP weights | GDP Tensor Cores | Routed MoE Tensor Cores |
|---|---|---|---|
| GDP weights only | MXFP8 | Off | Off |
| GDP Tensor Cores | MXFP8 | On | Off |
| MoE Tensor Cores | Original | Off | On |
| GDP + MoE Tensor Cores | MXFP8 | On | On |
| Stock image | Original | Off | Off |

The script disables trunk and head quantization, sparse W2, decode overlap
and shortlist tuning. It logs both stdout and stderr. A failed greedy check
skips the benchmark for that profile. The script proceeds to the remaining
profiles, attempts stock last and exits nonzero if any profile failed.
Verify the final stock health check after a failed run.

**Precision and scope.** The [CUDA kernels](patches/nc_phase3.cuh) use
SM121a block-scaled matrix multiplication for decode and verification of
up to 16 rows. They convert activations to MXFP8 with one scale per 32 values.
GDP uses MXFP8 weights from phase 2. Routed W1 and W2 use the checkpoint's
MXFP4 expert weights. Larger batches keep the existing prefill path. The
activation and weight conversions can change output. Greedy parity within
one profile does not establish accuracy against stock. Evaluate quality
and compare server decode tok/s on your workloads before enabling it.

To start one experimental profile directly, use the following command.
Direct startup skips the comparison script's GPU check.

```bash
GB10_PHASE3=1 DRAFTS=dflash2 ./start.sh restart
```

This enables both `TF_NEMOCHONK_TC_GDP` and `TF_NEMOCHONK_TC_MOE` and
includes the phase 2 loader. Set either switch to `0` to disable that path.
GDP Tensor Cores require `TF_NEMOCHONK_MX8_GDP=1`, set automatically unless
overridden. Check startup logs with
`docker logs nemochonk-nano-tf 2>&1 | grep 'GB10 phase 3'`.
With the default config, run `DRAFTS=dflash2 ./start.sh restart` to revert
a one-off experiment. Remove persistent experimental settings first if you
added them to your environment or config file.

## Overnight benchmark

Run this on an idle Spark. The sweep restarts the server for each of 32
profiles. Keep other clients disconnected. It uses your existing configuration
and API key, overrides the benchmark switches per profile and leaves both
configuration files untouched. No manual Docker build is required.

```bash
./scripts/overnight.sh --background
tail -f overnight-runs/latest/run.log
```

The background process detaches from the terminal. Ctrl+C in `tail` stops
only the log viewer. By default the sweep runs once with an eight-hour
budget including builds and startup. It can finish earlier. On completion,
timeout or a graceful stop it attempts to restart **stock DFlash2 with
one stream** if it started testing. In-flight requests and that final restart
can extend past the budget. Check `run.log` for `Stock DFlash2 online`.

| Profiles | Settings |
|---|---|
| 3 references | Stock DFlash2, stock MTP and serial decoding |
| 10 GDP and MoE profiles | For each drafter, test GDP weights only, GDP Tensor Cores, MoE Tensor Cores, both, and both with stream overlap |
| 7 DFlash2 trees | 32K and 64K shortlists with 3, 5 and 7 nodes, plus 32K with 15 nodes. Stock covers 64K with 15 nodes. |
| 6 phase 2 profiles | Overlap alone, with sparse W2 or with GDP MXFP8 weights, for each drafter |
| 6 combined profiles | Both Tensor Core paths with 32K and 64K shortlists and 3, 5 and 7 nodes |

Each phase 3 image must pass the GPU check before use. A failed check
skips that image for this run. Each drafted profile also compares one
greedy answer to serial generation. A mismatch skips its benchmark.
Experimental MXFP8 profiles can change quality even when that check passes.
The script never selects a winning configuration for deployment.

Each profile uses prose and Python, thinking off, top_k 20 and temperatures
1 and 0. Each workload and temperature gets one warm-up and five measured
requests of 256 output tokens. Server counter differences measure decode.
The script saves these files under `overnight-runs/latest/`, a link to a
timestamped run directory.

- `summary.md` ranks full-length results separately for each temperature.
  The score is the harmonic mean of the prose and Python median rates,
  giving each workload the same number of tokens. The table shows the
  change from stock DFlash2 and whether MXFP8 is enabled.
- `results.csv` contains per-workload medians, TTFT, tokens and milliseconds
  per round, draft acceptance and ranking eligibility.
- `plan.json` contains the exact tested switches. `progress.json` stores
  individual measurements. `run.log` includes build and startup errors.

```bash
cat overnight-runs/latest/summary.md
./scripts/overnight.sh --stop
./scripts/overnight.sh --resume --background
```

Only one sweep can run per checkout. A stop request takes effect between
requests or during a subprocess. Wait for the final log entry before
resuming. Resume reuses the saved sampling settings, skips completed
profiles and retries unfinished or failed profiles from their first request.
Use `--hours` for a new time budget. A fresh run keeps earlier reports.

```bash
# Preview without Docker or writes
./scripts/overnight.sh --dry-run

# Shorter sweep with the original sampling settings only
./scripts/overnight.sh --background --temperatures 1 --runs 3 --tokens 256 --hours 4
```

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

Startup is non-interactive. `./start.sh` reads the existing configuration or
uses defaults without creating or changing `model-config.env` or `.env`.
Run the memory checker separately when you want to review the settings.

## Start arguments

Extra arguments are forwarded to `tensorfold-nemochonk serve` after the defaults, so later
values win:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # disable speculative drafting
DRAFTS=dflash2 ./start.sh restart           # experimental external DFlash2 drafter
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

Run on the target Spark after starting the server; no arguments are required:

```bash
python3 tools/benchmark.py
```

Defaults: **prose and Python** decode workloads at concurrency **1, 2, 3, 4**, then prefill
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
  --api-key '<tensorfold-api-key>' \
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
1M-context model; start with a smaller `--contexts` list. If the API key was auto-generated,
pass it with `--api-key` or export `TENSORFOLD_API_KEY` first.

## Measured results

The tables below were provided as benchmark output from a target run. They predate the
Python-workload and default context/repetition changes; new default runs produce separate
Prose and Python tables, three decode repetitions, one prefill repetition, and prefill
contexts only through 128K unless larger contexts are explicitly requested.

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
