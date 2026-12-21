#!/usr/bin/env python3
"""Check which Mistral 5 Nano configurations fit in the target memory.

Evaluates a range of serving configurations, marks each with a green check
(fits) or a red cross (does not fit), recommends the best fitting
configuration, and can write it to ``model-config.env``.

The estimates separate weights, KV cache, prompt cache, drafter, runtime
overhead, and system reserve. They are planning estimates, not a guarantee:
actual usage depends on the runtime, driver, and workload.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Memory model estimates for Mistral 5 Nano on TensorFold (GB10 / SM12.1).
WEIGHTS_GB = 59.0  # resident checkpoint size estimate (MXFP4 checkpoint on disk)
# KV cache bytes per token = 2 * layers * kv_heads * head_dim * bytes_per_element.
# Mistral 5 Nano: 72 layers, 1 KV head, head_dim 256, fp8 KV cache (1 byte).
KV_BYTES_PER_TOKEN = 2 * 72 * 1 * 256 * 1
DRAFTER_GB = {"mtp": 0.5, "0": 0.0, "dflash2": 2.0}
RUNTIME_OVERHEAD_GB = 4.0  # CUDA graphs, buffers, allocator
RESERVE_GB = 8.0  # TENSORFOLD_MEMORY_RESERVE_GIB default

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "model-config.env"

# Candidate configurations: (context, parallel, prompt_cache_gib, drafts).
# The KV cache scales with context * parallel, so higher parallelism leaves less
# room for context. Contexts are swept per parallel level (x1..x4) to expose that
# tradeoff and show the largest context that still fits at each concurrency.
_PROMPT_CACHE_GIB = 16.0
_DRAFTS = "mtp"
_CONTEXTS_BY_PARALLEL = {
    1: (1048576, 524288, 262144, 131072, 65536),
    2: (524288, 262144, 131072),
    3: (262144, 131072),
    4: (262144, 131072, 65536),
}
# Prompt-cache sweep: the matrix above uses the 16 GiB default. These extra
# configurations hold context/concurrency fixed and vary the prompt-cache budget
# to show how much cache still fits at a large (1M) versus a reduced (256K)
# context. The KV cache and prompt cache compete for the same memory.
_CACHE_SWEEP_CONTEXTS = (1048576, 262144)
_CACHE_SWEEP_SIZES_GIB = (8.0, 32.0)
CONFIGS_TO_CHECK = [
    (context, parallel, _PROMPT_CACHE_GIB, _DRAFTS)
    for parallel in sorted(_CONTEXTS_BY_PARALLEL)
    for context in _CONTEXTS_BY_PARALLEL[parallel]
] + [
    (context, 1, cache_gib, _DRAFTS)
    for context in _CACHE_SWEEP_CONTEXTS
    for cache_gib in _CACHE_SWEEP_SIZES_GIB
]


def estimate_gb(context: int, parallel: int, prompt_cache_gib: float, drafts: str) -> dict:
    kv_gb = KV_BYTES_PER_TOKEN * context * parallel / 1024**3
    drafter_gb = DRAFTER_GB.get(drafts, 0.5)
    total = (
        WEIGHTS_GB
        + kv_gb
        + prompt_cache_gib
        + drafter_gb
        + RUNTIME_OVERHEAD_GB
        + RESERVE_GB
    )
    return {
        "weights_gb": WEIGHTS_GB,
        "kv_cache_gb": kv_gb,
        "prompt_cache_gb": prompt_cache_gib,
        "drafter_gb": drafter_gb,
        "runtime_overhead_gb": RUNTIME_OVERHEAD_GB,
        "reserve_gb": RESERVE_GB,
        "total_gb": total,
    }


def fmt_context(context: int) -> str:
    if context >= 1048576 and context % 1048576 == 0:
        return f"{context // 1048576}M"
    if context >= 1024 and context % 1024 == 0:
        return f"{context // 1024}K"
    return str(context)


def mark(fits: bool, use_color: bool) -> str:
    if fits:
        return "\033[32m✓\033[0m" if use_color else "✓"
    return "\033[31m✗\033[0m" if use_color else "✗"


def build_config_text(rec: dict) -> str:
    return (
        "# Written by scripts/check_memory.py (memory fit check).\n"
        "# Other settings use the built-in defaults; edit this file to customise.\n"
        f"CONTEXT={rec['context']}\n"
        f"PARALLEL={rec['parallel']}\n"
        f"PROMPT_CACHE_GIB={rec['prompt_cache_gib']:g}\n"
        f"DRAFTS={rec['drafts']}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-gb", type=float, default=128.0, help="Target memory in GB")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of a report")
    parser.add_argument("--no-prompt", action="store_true", help="Do not ask about writing the config")
    parser.add_argument("--write", action="store_true", help="Write the recommended config without asking")
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Where to write the config (default: repo model-config.env)",
    )
    args = parser.parse_args()

    results = []
    for context, parallel, prompt_cache_gib, drafts in CONFIGS_TO_CHECK:
        est = estimate_gb(context, parallel, prompt_cache_gib, drafts)
        fits = est["total_gb"] <= args.target_gb
        results.append(
            {
                "context": context,
                "parallel": parallel,
                "prompt_cache_gib": prompt_cache_gib,
                "drafts": drafts,
                "estimate": est,
                "fits": fits,
                "headroom_gb": args.target_gb - est["total_gb"],
            }
        )

    if args.json:
        print(json.dumps({"target_gb": args.target_gb, "results": results}, indent=2))
        return 0

    use_color = sys.stdout.isatty()
    fitting = [r for r in results if r["fits"]]
    # Recommend the largest context that fits. Ties break toward the lowest
    # concurrency and the default prompt-cache budget, so the cache sweep never
    # changes the recommendation away from the default configuration.
    recommended = (
        min(
            fitting,
            key=lambda r: (
                -r["context"],
                r["parallel"],
                abs(r["prompt_cache_gib"] - _PROMPT_CACHE_GIB),
            ),
        )
        if fitting
        else None
    )

    print("Mistral 5 Nano memory fit check")
    print(f"Target memory: {args.target_gb:g} GB")
    print()
    for r in results:
        label = (
            f"{fmt_context(r['context'])} ctx, x{r['parallel']}, "
            f"{r['prompt_cache_gib']:g} GiB cache, {r['drafts']}"
        )
        if r["fits"]:
            detail = f"{r['estimate']['total_gb']:.1f} GB used, {r['headroom_gb']:.1f} GB free"
        else:
            detail = f"{r['estimate']['total_gb']:.1f} GB used, over by {-r['headroom_gb']:.1f} GB"
        print(f"  {mark(r['fits'], use_color)} {label}: {detail}")
    print()

    if recommended is None:
        print("No configuration fits the target memory.")
        print("Reduce the prompt cache or use a machine with more memory.")
        return 1

    rec = recommended
    rec_label = (
        f"{fmt_context(rec['context'])} context, x{rec['parallel']}, "
        f"{rec['prompt_cache_gib']:g} GiB cache, {rec['drafts']}"
    )
    if use_color:
        rec_label = f"\033[1;32m{rec_label}\033[0m"
    print(f"Recommended: {rec_label}")
    print(
        f"  Estimated memory: {rec['estimate']['total_gb']:.1f} GB "
        f"({rec['headroom_gb']:.1f} GB headroom)"
    )
    print()

    if args.no_prompt:
        return 0

    if args.write:
        answer = "y"
    else:
        try:
            if args.config_path.exists():
                answer = input(
                    f"{args.config_path} already exists. Overwrite with the recommended config? [y/N] "
                )
            else:
                answer = input(f"Write the recommended config to {args.config_path}? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            print()
            print("Not writing the config.")
            return 0

    if answer.strip().lower() not in ("y", "yes"):
        print("Not writing the config.")
        return 0

    try:
        args.config_path.write_text(build_config_text(rec), encoding="utf-8")
    except OSError as exc:
        print(f"Could not write {args.config_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
