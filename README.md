# Mistral 5 Nano on one DGX Spark / GX10 with TensorFold

An all-in-one recipe for serving the official **Mistral 5 Nano** open-weight checkpoint,
`mistralai/NemoChonk-Nano-95B-A7B-Preview`, on a single NVIDIA DGX Spark or GX10 (GB10,
SM12.1, 128 GB unified memory) with the dedicated TensorFold NemoChonk CUDA server.

The repository contains the Docker build, Hugging Face download logic, a separate
model-configuration file, start/stop/status scripts, an OpenAI-compatible API smoke test,
and offline validation. All model weights are downloaded at runtime; no weights are stored
in Git.

> **Compatibility note:** Mistral's official model card recommends Mistral's vLLM fork.
> This recipe instead uses TensorFold's dedicated `tensorfold-nemochonk` source build at
> the pinned commit below. It is a community integration, not an official Mistral or NVIDIA
> support statement. The default uses the checkpoint's built-in MTP head; the optional
> external DFlash2 route is experimental and no GB10 performance patch is applied.

## Quick start

Prerequisites:

- One DGX Spark/GX10 with GB10/SM12.1 and 128 GB unified memory.
- Linux on aarch64, Docker, and the NVIDIA Container Toolkit/runtime.
- A NVIDIA driver supported by the pinned TensorFold release (R580 or newer).
- Approximately 80 GB free disk space for the checkpoint, plus space for the Docker image.
- Network access to Hugging Face and the pinned build dependencies on the first run.

```bash
# Optional: inspect the exact command without building or starting anything.
DRY_RUN=1 ./start.sh

# First run: build the image, download the official checkpoint, start, and smoke-test.
./start.sh

# Later operations.
./status.sh
./start.sh restart
./stop.sh
```

The default API listens on `0.0.0.0:18300`, so it is reachable at
`http://<spark-address>:18300/v1` **when the API key is supplied**. The local health check
uses `http://127.0.0.1:18300`. The first build can take a long time because it compiles
the SM12.1 CUDA kernels. The checkpoint is approximately 59 GiB on disk.

## Model configuration file

Edit **`model-config.env`** to change the model and serving settings. It is gitignored
because it can contain an API key. A tracked template is available at
**`model-config.env.example`**; copy it if you want a fresh configuration.

```bash
cp model-config.env.example model-config.env
# Edit model-config.env, then restart:
./start.sh restart
```

Configuration precedence is:

1. Environment variables, such as `PORT=19000 ./start.sh`.
2. `model-config.env` in the repository.
3. Built-in defaults in `scripts/config.sh`.

If `model-config.env` is absent, `.env` is used as a legacy fallback. You can also select
another file explicitly with `MODEL_CONFIG=/path/to/file ./start.sh`.

### Current defaults

| Setting | Default | Explanation / other options |
|---|---|---|
| `MODEL_ID` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Official Mistral 5 Nano checkpoint on Hugging Face. |
| `MODEL_REVISION` | `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Pinned checkpoint snapshot. Set empty to follow the cached `main` ref. |
| `DRAFTS` | `mtp` | `mtp`: built-in MTP; `0`: no drafting; `dflash2`: experimental external drafter. |
| `DRAFTER_ID` | `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` | Used only with `DRAFTS=dflash2`. |
| `DRAFTER_REVISION` | `58774b4a72a121a0ed1dfdb33de1504649b11a3f` | Pinned DFlash2 snapshot. |
| `HOST` | `0.0.0.0` | Listen on all interfaces. A non-loopback bind requires an API key. Use `127.0.0.1` for local-only access. |
| `PORT` | `18300` | HTTP API port. |
| `SERVED_NAME` | `nemochonk-nano-95b` | Model id advertised by the OpenAI-compatible API. |
| `CONTEXT` | `1048576` | Prompt-plus-reply token window. Allowed range: 1–1048576. Lower it to reduce memory use. |
| `PARALLEL` | `1` | Concurrent streams. Allowed range: 1–8; more streams increase memory and contention. |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB; must be a non-negative number. |
| `MAX_TOKENS` | `32768` | Default completion-token limit; request-level values can override it. |
| `TEMPERATURE` | `1.0` | Default sampling temperature; `0` is greedy. |
| `TOP_P` | `1.0` | Default nucleus-sampling value. |
| `TOP_K` | `0` | Default top-k value; `0` disables top-k limiting. |
| `TENSORFOLD_API_KEY` | empty | API key. Leave empty to generate one on the first real start, or set a strong key manually. |
| `API_KEY_FILE` | `$HOME/.local/state/nemochonk-nano-tf/api_key` | File used for an automatically generated key; created with mode `600`. |
| `AUTO_GENERATE_API_KEY` | `1` | `1` generates a missing key for a non-loopback bind; `0` requires you to configure one. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold. |
| `HF_HUB_OFFLINE` | `0` | `0` allows interrupted downloads to resume or be repaired; `1` forces offline mode and prevents repair. |
| `HF_TOKEN` / token file | unset | Optional Hugging Face token. If absent, a warning is shown before downloads because unauthenticated downloads can be slower or rate-limited. |
| `TF_NEMOCHONK_GRAPHS` | `1` | Enable TensorFold CUDA graph capture. |
| `TF_NEMOCHONK_SHORTLIST` | `1` | Enable the draft shortlist. |
| `TF_NEMOCHONK_MTP` | `1` | Enable the checkpoint's built-in MTP path. |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout in seconds. |
| `STOP_TIMEOUT` | `30` | Graceful container-stop timeout in seconds. |
| `FOREGROUND` | `0` | `1` follows container logs and exits with the server. |
| `DRY_RUN` | `0` | `1` prints the Docker command without building, downloading, stopping, or starting. |
| `PREPARE` | `auto` | `0` skips image/model preparation; any other value runs the idempotent prepare script. |
| `MEM_CHECK` | `1` | `1` performs the host memory preflight; `0` bypasses only that check. |
| `MEM_NEED_GIB` | `90` | Estimated host memory needed by the preflight. Adjust for your workload. |
| `HF_CACHE` | `$HOME/.cache/huggingface` | Hugging Face cache mounted read-only into the container. |
| `KERNEL_CACHE` | `$HOME/.cache/tensorfold-nemochonk` | CUDA kernel-cache directory mounted at `/cache`. |
| `STATE_DIR` | `$HOME/.local/state/nemochonk-nano-tf` | Locks, generated API key, and runtime state. |
| `LOG_DIR` | `$HOME/.cache/tensorfold-nemochonk/logs` | Archived container logs. |
| `CONTAINER_NAME` | `nemochonk-nano-tf` | Docker container name. |
| `IMAGE` | `tensorfold-nemochonk:main-dcb3079-sm121` | Docker image name; normally leave unchanged. |
| `TF_REF` / `TF_SM` | `dcb30798…` / `121` | Pinned TensorFold source commit and CUDA architecture. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA base image for the Docker build. |

The full model window and one stream are the requested defaults. If the Spark runs out of
memory, lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an
unfitting configuration safe.

## Start arguments

Extra arguments are forwarded to `tensorfold-nemochonk serve` after the defaults, so
later values take precedence:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # disable speculative drafting
DRAFTS=dflash2 ./start.sh restart           # experimental external DFlash2 drafter
FOREGROUND=1 ./start.sh                     # follow logs in the foreground
DRY_RUN=1 ./start.sh --context 65536        # print the Docker command only
```

## API key and client access

For the default `HOST=0.0.0.0`, a key is mandatory. If `TENSORFOLD_API_KEY` is empty,
the first real `./start.sh` generates a random key with Python's `secrets` module and
stores it in `API_KEY_FILE` with mode `600`. The key is not printed by the script.
You can instead put a strong key directly in `model-config.env` or the environment.

Clients must send the key as a bearer token:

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

For an OpenAI client, use `http://<spark-address>:18300/v1` as `base_url`, the model id
`nemochonk-nano-95b`, and the same bearer key. For local-only access, set `HOST=127.0.0.1`
in `model-config.env` and restart.

## Docker preparation separately

```bash
scripts/prepare.sh                 # build image and download required weights
scripts/prepare.sh --image-only    # build only
scripts/prepare.sh --download-only # download only
scripts/prepare.sh --rebuild       # force an image rebuild
```

The Dockerfile uses `nvcr.io/nvidia/pytorch:26.07-py3` as its base and builds
`tensorfold-nemochonk` from TensorFold commit
`dcb30798b53d3b49da5f5bf829f9460ad80c9dcc` with Zig 0.17.0 and `nvcc` for SM12.1.
The grammar library and notices come from the SHA-256-verified official TensorFold
v1.4.7 linux-aarch64 release archive. The image does not contain model weights.

If no Hugging Face token is configured, `prepare.sh` prints a warning before a download.
For potentially faster or less rate-limited downloads, use:

```bash
export HF_TOKEN=hf_your_token
# or authenticate interactively:
hf auth login
```

## Offline preparation

Offline use requires two steps: create one compressed bundle on an online machine, then use that
bundle on the offline device. The online script includes only the required HF `blobs`, `snapshots`,
and `refs`, plus `image.tar` and `bundle.json`. It uses gzip compression level 9 and excludes
unnecessary cache metadata to keep the archive as small as practical.

### On an online machine (macOS, Linux, or Windows)

```bash
scripts/prepare-offline.sh --output /path/mistral-5-nano-offline.tar.gz
```

The online wrapper stores the Hugging Face cache by default in `./.offline-cache` in the invocation
directory, not under your home directory. Use `--cache-dir /path/to/cache` (or the alias
`--model-cache`) to choose another location. `scripts/prepare.sh` also accepts `--cache-dir`.

The default command downloads or repairs missing model weights and, on Linux, builds a missing
compatible Docker image. To use an existing image archive instead:

```bash
scripts/prepare-offline.sh \
  --image-archive /path/existing-image.tar \
  --output /path/mistral-5-nano-offline.tar.gz
```

Use `--skip-prepare` when the model cache is already complete and you do not want downloads or
builds. Use `--model-cache PATH` for a non-default HF cache.

**Platform note:** the CUDA image must be built on Linux or supplied as an existing image archive.
macOS and Windows can package a compatible local image or `--image-archive`, but cannot be relied on
to build the NVIDIA CUDA image themselves. The shell wrapper works in Bash on macOS/Linux and in
Git Bash or WSL on Windows. For native Windows, use Python 3 and invoke
`scripts/offline_bundle.py create` with the same options; Docker Desktop is needed for `docker save`,
or provide `--image-archive`.

If neither the `hf` CLI nor Python `huggingface_hub` is installed, `prepare.sh` falls back to
`scripts/hf_download.py`, which uses only Python's standard library for public repositories. It
supports resumable `.part` downloads and writes the HF cache layout. For gated or private
repositories, install `hf` or `huggingface_hub` and configure a Hugging Face token.

Both the download and the bundle step report progress: an in-place bar with percentage, speed and
ETA on a terminal, or periodic lines when output is redirected to a log. Pass `--quiet` to
`scripts/hf_download.py` or `scripts/offline_bundle.py create` to suppress it. Interrupting a
download with Ctrl+C is safe; rerun the command to resume from the `.part` files.

### On the offline device

```bash
scripts/use-offline.sh --bundle /path/mistral-5-nano-offline.tar.gz

# Or only unpack, validate, and load the image:
scripts/use-offline.sh --bundle /path/mistral-5-nano-offline.tar.gz --prepare-only
```

The offline script safely extracts the bundle, validates every indexed shard, loads `image.tar` only
when needed, verifies the image labels, and starts with `HF_HUB_OFFLINE=1 PREPARE=0`. It never
downloads weights, builds the engine, or contacts a registry. Extraction defaults to `./.offline-bundle`
in the invocation directory; reuse that directory for the same bundle or select a new `--work-dir`
for a different bundle. The offline device needs Docker with the NVIDIA runtime and
enough disk space for the extracted weights and image.

## Performance

### Memory Fit Check

Before running the model on a DGX Spark (128GB RAM), verify that your configuration fits:

```bash
python3 scripts/check_memory.py --context 1048576 --parallel 1 --prompt-cache-gib 16 --drafts mtp
```

This script estimates memory usage by separating:
- **Weights**: Model checkpoint size (~59GB for Mistral 5 Nano)
- **KV cache**: Depends on context length and parallel streams
- **Prompt cache**: User-configured cache budget
- **Drafter**: Memory for MTP or DFlash2 speculative decoding
- **Runtime overhead**: CUDA graphs, buffers, etc.
- **Reserve**: Memory kept free for the system

The script reports whether the configuration fits within 128GB and provides suggestions if it exceeds the target.

### Benchmarking

Run the benchmark on the target Spark after starting the server. No arguments are required:

```bash
python3 tools/benchmark.py
```

The defaults use both **prose and Python** decode workloads at concurrency **1, 2, 3, and 4**,
followed by prefill at **4K, 8K, 16K, 32K, 64K, and 128K**. Decode uses **3 repetitions** and
reports the median; prefill uses **1 repetition** by default. Sampling remains temperature **1**,
thinking **on**, and **top_k 20**. Headings identify the backend, MTP state, and workload:

```text
Decode (Mistral 5 Nano · tensorfold MTP on, Prose · temp 1 · thinking on · top_k 20)
Decode (Mistral 5 Nano · tensorfold MTP on, Python · temp 1 · thinking on · top_k 20)
```

Use `--mtp on`, `--mtp off`, or `--mtp both` to select the TensorFold modes. TensorFold receives
the request-level `draft` switch. The server must have MTP available for the `on` run.
Use `--workloads prose python` to select multiple decode workloads; the default is both.
The Python workload is a substantial TTL-cache implementation task with tests, typing, persistence,
concurrency handling, and enough requested detail to generate a long code completion.

### Parallel preflight check

Before benchmarking, the script tries to read the effective `--parallel` value from the
`nemochonk-nano-tf` Docker container. If Docker inspection is unavailable, it falls back to
`PARALLEL` in `model-config.env` (or `MODEL_CONFIG`). By default it requires that value to equal
the **largest requested concurrency**. For the default ×1–×4 report, set `PARALLEL=4` and restart
the server first. Lower concurrency levels are valid subsets of that capacity.

```bash
# Fail clearly instead of benchmarking with an unsuitable server setting.
python3 tools/benchmark.py --concurrency 1 2 3 4

# Explicitly permit a larger server pool, or skip the check for a remote server.
python3 tools/benchmark.py --allow-larger-parallel
python3 tools/benchmark.py --skip-parallel-check
```

### Optional vLLM comparison

Provide working vLLM endpoints to include a baseline in the same Markdown report. Use separate
endpoints because vLLM MTP is configured on the server, not by the TensorFold request field:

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

`--vllm-url` must point to a working vLLM server **with MTP enabled**; `--vllm-no-mtp-url` must
point to a working vLLM server **with MTP disabled**. Use `--vllm-api-key` if that server requires
authentication. The script does not start vLLM or verify its installation; both endpoints must
already be running with the same model and comparable serving settings. No vLLM installation is
verified in this development environment.

Stdout is Markdown with the requested columns: **Concurrency, Aggregate tok/s, Per-stream
tok/s, TTFT** for decode and **Context, Prefill tok/s, TTFT, Prompt tokens** for prefill.
Decode results are reported in separate Prose and Python tables for every engine and MTP configuration.
Prefill is run only once per engine and MTP configuration, never once per decode workload.
Paste newly generated tables below this section when you have new measurements from your Spark.
The supplied benchmark results are included under **Measured results** below.
Default prefill contexts never exceed 128K. Larger contexts are used only when explicitly supplied
with `--contexts`, for example `--contexts 262144`.

Useful options:

```bash
# Default: both workloads, three decode runs, and one prefill run.
python3 tools/benchmark.py

# Quick decode-only run at selected concurrency levels.
python3 tools/benchmark.py --skip-prefill --concurrency 1 2 4

# Python-only decode benchmark.
python3 tools/benchmark.py --workloads python --skip-prefill

# Quick prefill-only run at selected context sizes.
python3 tools/benchmark.py --skip-decode --contexts 4096 8192 16384 --prefill-runs 1

# Explicitly request a larger context; this is never a default.
python3 tools/benchmark.py --skip-decode --contexts 262144

# Change the report label, sampling, or thinking behavior.
python3 tools/benchmark.py --label 'My model' --top-k 20 --no-thinking
```

`--container` changes the container inspected for the parallel preflight check.
`--runs N` sets decode repetitions (default 3) and reports their median.
`--prefill-runs N` sets prefill repetitions (default 1) and reports their median.
`--timeout` sets the per-request timeout.
The full default prefill sweep can take a long time on a 1M-context model; start with a
smaller `--contexts` list. If the API key was generated automatically, pass its contents
with `--api-key` or export `TENSORFOLD_API_KEY` first.

### Measured results (previous prose-only run)

The following results were provided as benchmark output. They are included as measured results;
they predate the Python-workload and default context/repetition changes. New default runs produce
separate Prose and Python tables, three decode repetitions, one prefill repetition, and prefill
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

Both reports used the following measurement notes:

Measured with `tools/benchmark.py`. Aggregate is total completion tokens divided by wall time;
per-stream is aggregate divided by concurrency; TTFT is the mean time to the first streamed
content/reasoning token. Prefill tok/s is prompt tokens divided by TTFT. Results use the median
of `--runs`. If usage is omitted by a compatible server, whitespace token count is a fallback.
TensorFold MTP state is selected per request; vLLM MTP state must be configured on its endpoint.

## Validation

Offline checks do not need Docker, a GPU, or model downloads:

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
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact
output for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. The benchmark results above were supplied from a target run. This development
environment itself has no Docker or NVIDIA GPU, so no additional build, download, or serving
run is claimed here.

## Logs and troubleshooting

```bash
docker logs -f nemochonk-nano-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Interrupted download:** run `scripts/prepare.sh` again. It validates every indexed shard,
  resumes missing files, and only forces a fresh download if normal repair is insufficient.
  If `HF_HUB_OFFLINE=1`, set it to `0` first so the repair can access the network.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **API authentication fails:** check `TENSORFOLD_API_KEY` and the generated `API_KEY_FILE`.
- **DFlash2 is slow or fails:** it is experimental; use the default `DRAFTS=mtp` or
  `DRAFTS=0` while diagnosing the dedicated engine build.

## Licenses and attribution

The recipe code is provided under the MIT license in `LICENSE`. TensorFold is
Apache-2.0; its license, notices, and third-party notices are copied into the image.
The NVIDIA base image and its software remain under NVIDIA's terms.

The official model and the optional DFlash2 drafter use the **Mistral 5 Ecosystem
Open-Weight License**, not Apache-2.0. Review the model license before use, including
its commercial restrictions. See `NOTICE` and `CREDITS.md` for source links.
