# Mistral 5 Nano on one DGX Spark / GX10 with TensorFold

An all-in-one recipe for serving the official **Mistral 5 Nano** open-weight checkpoint,
`mistralai/NemoChonk-Nano-95B-A7B-Preview`, on a single NVIDIA DGX Spark or GX10 (GB10,
SM12.1, 128 GB unified memory) with the dedicated TensorFold NemoChonk CUDA server.

The repository contains the Docker build, Hugging Face download logic, safe defaults,
start/stop/status scripts, an OpenAI-compatible API smoke test, and offline validation.
All model weights are downloaded at runtime; no weights are stored in Git.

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

The default API is **loopback only** at `http://127.0.0.1:8888/v1`, with model id
`nemochonk-nano-95b`. The first build can take a long time because it compiles the
SM12.1 CUDA kernels. The checkpoint is approximately 59 GiB on disk.

## Start arguments and defaults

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

Defaults are defined in `scripts/config.sh` and can be overridden in `.env` (copy
`.env.example` first) or with environment variables. Environment variables win over
`.env`.

| Setting | Default | Meaning |
|---|---:|---|
| `MODEL_ID` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Official Hugging Face checkpoint |
| `MODEL_REVISION` | `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Pinned checkpoint snapshot |
| `DRAFTS` | `mtp` | `mtp`, `0`, or experimental `dflash2` |
| `HOST` | `127.0.0.1` | Loopback unless an API key is configured |
| `PORT` | `8888` | HTTP API port |
| `SERVED_NAME` | `nemochonk-nano-95b` | OpenAI model id |
| `CONTEXT` | `131072` | Prompt-plus-reply token window; maximum 1048576 |
| `PARALLEL` | `4` | Concurrent streams, 1–8 |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB |
| `MAX_TOKENS` | `32768` | Default completion-token limit |
| `TEMPERATURE` | `1.0` | Default sampling temperature |
| `TOP_P` | `1.0` | Default nucleus sampling value |
| `TOP_K` | `0` | Default top-k value |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout in seconds |
| `STOP_TIMEOUT` | `30` | Graceful container-stop timeout |

The checkpoint also supports a 1M-token window, but a larger window increases memory
pressure. Lower `CONTEXT`, `PARALLEL`, or `PROMPT_CACHE_GIB` if the Spark runs out of
memory. `MEM_CHECK=0` bypasses the host memory preflight only; it does not make an
unfitting configuration safe.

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

## API example

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-95b",
    "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

Use `http://<spark-address>:8888/v1` as the OpenAI `base_url` only after explicitly
configuring LAN access. For a non-loopback bind, both `HOST=0.0.0.0` and a strong
`TENSORFOLD_API_KEY` are required; otherwise `start.sh` refuses to expose the API.
Pass the key to clients as a bearer token.

## Validation

Offline checks do not need Docker, a GPU, or model downloads:

```bash
python3 -m unittest discover -s tests -v
```

Against a running server:

```bash
python3 tools/smoke.py --url http://127.0.0.1:8888
python3 tools/check.py --url http://127.0.0.1:8888 \
  --model nemochonk-nano-95b --drafted
```

`tools/check.py --drafted` compares greedy output with drafting enabled against
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact
output for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. The Docker build, model download, and actual GB10/SM12.1 serving run must
still be validated on the target DGX Spark/GX10; this development environment has no
Docker or NVIDIA GPU.

## Logs and troubleshooting

```bash
docker logs -f nemochonk-nano-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **Non-loopback access is rejected:** configure `TENSORFOLD_API_KEY` as described above.
- **DFlash2 is slow or fails:** it is experimental; use the default `DRAFTS=mtp` or
  `DRAFTS=0` while diagnosing the dedicated engine build.

## Licenses and attribution

The recipe code is provided under the MIT license in `LICENSE`. TensorFold is
Apache-2.0; its license, notices, and third-party notices are copied into the image.
The NVIDIA base image and its software remain under NVIDIA's terms.

The official model and the optional DFlash2 drafter use the **Mistral 5 Ecosystem
Open-Weight License**, not Apache-2.0. Review the model license before use, including
its commercial restrictions. See `NOTICE` and `CREDITS.md` for source links.
