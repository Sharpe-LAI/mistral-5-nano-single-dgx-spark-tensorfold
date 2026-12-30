# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `CYBER=1` selects the `sharpe-nl/NemoChonk-Nano-95B-A7B-Preview-Cyber`
  checkpoint; `CYBER=0` keeps the official default.
- Single-stream GB10 Tree-MTP with three nodes, a 64K draft shortlist, GPU top-k
  and decode overlap. Set `GB10_PROFILE=stock` to use the original engine.

### Changed

- Local TensorFold benchmarks automatically read the launcher's configured or
  generated API key. Explicit credentials still take precedence.
- Compatible single-stream MTP launches now use the tuned image and default to
  top-k 20 with thinking on and high effort. Existing sampling settings still apply.
- Startup runs unattended. The optional memory configuration wizard remains
  available through `python3 scripts/check_memory.py`.

### Fixed

## [1.0.0] - 2026-12-21

Initial public release of the Mistral 5 Nano single-DGX-Spark TensorFold recipe.

### Added

- Mistral 5 Nano single-Spark TensorFold recipe: Docker image plus start/stop/status
  scripts running a dedicated `tensorfold-nemochonk` CUDA server pinned to one
  GB10/SM12.1 device.
- Editable `model-config.env` with the requested serving defaults (host, port,
  context length, parallelism, prompt-cache budget, and draft backend).
- Decode and prefill benchmark report generator (`tools/benchmark.py`).
- Parallel preflight check and MTP-on/off backend comparisons.
- Validation and repair of incomplete Hugging Face snapshots.
- A warning when no Hugging Face token is configured.
- Measured TensorFold benchmark results in the README.
- Python workloads and separate benchmark run controls.
- Offline model and image preparation workflow (`prepare-offline.sh` / `use-offline.sh`).
- Compressed, checksum-verified offline model bundles.
- Local cache options and a standard-library-only offline download fallback
  (`scripts/hf_download.py`).
- Memory fit check for DGX Spark configurations (`scripts/check_memory.py`).
- Download and bundle progress reporting.
- A safe uninstall script that removes only recipe-owned resources.

### Changed

- README restructured for clarity and scannability.
- Memory fit check reworked into a multi-config report with an env writer.
- Memory fit check now sweeps concurrency ×1–×4.
- Memory fit check now sweeps the prompt-cache budget.
- Per-setting replacement is offered when `model-config.env` already exists.
- Optional DFlash2 drafter settings are commented out in `model-config.env.example`.

### Fixed

- Config parsing on older Bash versions.
- Interrupted downloads are handled cleanly and can resume.
- Interrupted downloads are distinguished from network failures.
- The image build is attempted on macOS instead of being refused.
- The CUDA image build is serialized on macOS to avoid out-of-memory failures in
  the Docker Desktop build VM.

[Unreleased]: https://github.com/Sharpe-LAI/mistral-5-nano-single-dgx-spark-tensorfold/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Sharpe-LAI/mistral-5-nano-single-dgx-spark-tensorfold/releases/tag/v1.0.0
