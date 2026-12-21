#!/usr/bin/env python3
"""Check if the model configuration fits within DGX Spark 128GB RAM.

This script analyzes memory requirements for Mistral 5 Nano on TensorFold,
separating weights, KV cache, prompt cache, drafter, and runtime overhead.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def parse_size(size_str: str) -> int:
    """Parse size string like '59GB' or '16GiB' to bytes."""
    size_str = size_str.strip().upper()
    if size_str.endswith('GIB'):
        return int(float(size_str[:-3]) * 1024**3)
    if size_str.endswith('GB'):
        return int(float(size_str[:-2]) * 1000**3)
    if size_str.endswith('MIB'):
        return int(float(size_str[:-3]) * 1024**2)
    if size_str.endswith('MB'):
        return int(float(size_str[:-2]) * 1000**2)
    if size_str.endswith('KIB'):
        return int(float(size_str[:-3]) * 1024)
    if size_str.endswith('KB'):
        return int(float(size_str[:-2]) * 1000)
    return int(float(size_str))


def estimate_memory(model_config: dict, args: argparse.Namespace) -> dict:
    """Estimate memory usage based on model and configuration."""
    # Base model checkpoint size (from Hugging Face API)
    # Mistral 5 Nano: ~59GB on disk, but loaded into memory differently
    checkpoint_size_gb = 59.0

    # TensorFold loads weights in specific formats
    # For GB10/SM12.1 with LBF11 + MXFP4, weights are loaded efficiently
    # Estimate: checkpoint size is roughly the resident model size for this format
    weights_gb = checkpoint_size_gb

    # KV cache depends on context length and parallel streams
    # Mistral 5 Nano has 72 layers, 16 heads, 1 KV head, head_dim 256
    # KV cache per token: 2 * n_layers * n_kv_heads * head_dim * 2 bytes (bf16)
    # But with fp8_kv_cache in params.json, it's 1 byte per element
    n_layers = 72
    n_kv_heads = 1
    head_dim = 256
    bytes_per_element = 1  # fp8_kv_cache from params.json

    kv_per_token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_element
    kv_cache_gb = (args.context * kv_per_token * args.parallel) / (1024**3)

    # Prompt cache (user-configured)
    prompt_cache_gb = float(args.prompt_cache_gib)

    # Drafter memory (if enabled)
    drafter_gb = 0.0
    if args.drafts == "mtp":
        # Built-in MTP head is part of the checkpoint, minimal extra memory
        drafter_gb = 0.5  # conservative estimate
    elif args.drafts == "dflash2":
        # DFlash2 drafter is 1.84GB
        drafter_gb = 2.0

    # Runtime overhead (CUDA graphs, buffers, etc.)
    runtime_overhead_gb = 4.0  # conservative estimate

    # Memory reserve (user-configured)
    reserve_gb = float(args.memory_reserve_gib)

    total_gb = weights_gb + kv_cache_gb + prompt_cache_gb + drafter_gb + runtime_overhead_gb + reserve_gb

    return {
        "weights_gb": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "prompt_cache_gb": prompt_cache_gb,
        "drafter_gb": drafter_gb,
        "runtime_overhead_gb": runtime_overhead_gb,
        "reserve_gb": reserve_gb,
        "total_gb": total_gb,
    }


def check_fit(memory_estimate: dict, target_gb: float = 128.0) -> dict:
    """Check if the configuration fits within target memory."""
    total = memory_estimate["total_gb"]
    fits = total <= target_gb
    headroom = target_gb - total

    return {
        "fits": fits,
        "total_gb": total,
        "target_gb": target_gb,
        "headroom_gb": headroom,
        "utilization_pct": (total / target_gb) * 100,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=1048576, help="Context window size")
    parser.add_argument("--parallel", type=int, default=1, help="Parallel streams")
    parser.add_argument("--prompt-cache-gib", type=float, default=16.0, help="Prompt cache in GiB")
    parser.add_argument("--drafts", choices=["mtp", "0", "dflash2"], default="mtp", help="Drafting mode")
    parser.add_argument("--memory-reserve-gib", type=float, default=8.0, help="Memory reserve in GiB")
    parser.add_argument("--target-gb", type=float, default=128.0, help="Target memory in GB (DGX Spark default: 128)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    memory_estimate = estimate_memory({}, args)
    fit_result = check_fit(memory_estimate, args.target_gb)

    if args.json:
        print(json.dumps({"memory_estimate": memory_estimate, "fit_result": fit_result}, indent=2))
        return 0 if fit_result["fits"] else 1

    print("Memory Fit Check for Mistral 5 Nano on DGX Spark")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Context: {args.context:,} tokens")
    print(f"  Parallel streams: {args.parallel}")
    print(f"  Prompt cache: {args.prompt_cache_gib} GiB")
    print(f"  Drafting: {args.drafts}")
    print(f"  Memory reserve: {args.memory_reserve_gib} GiB")
    print()
    print("Memory Estimate:")
    print(f"  Weights: {memory_estimate['weights_gb']:.1f} GB")
    print(f"  KV cache: {memory_estimate['kv_cache_gb']:.1f} GB")
    print(f"  Prompt cache: {memory_estimate['prompt_cache_gb']:.1f} GB")
    print(f"  Drafter: {memory_estimate['drafter_gb']:.1f} GB")
    print(f"  Runtime overhead: {memory_estimate['runtime_overhead_gb']:.1f} GB")
    print(f"  Reserve: {memory_estimate['reserve_gb']:.1f} GB")
    print(f"  Total: {memory_estimate['total_gb']:.1f} GB")
    print()
    print("Fit Result:")
    print(f"  Target: {args.target_gb:.0f} GB")
    print(f"  Utilization: {fit_result['utilization_pct']:.1f}%")
    print(f"  Headroom: {fit_result['headroom_gb']:.1f} GB")
    if fit_result["fits"]:
        print("  ✓ Configuration fits within target memory")
        return 0
    else:
        print("  ✗ Configuration exceeds target memory")
        print()
        print("Suggestions:")
        if memory_estimate["kv_cache_gb"] > 10:
            print(f"  - Reduce context from {args.context:,} to {args.context // 2:,} tokens")
        if memory_estimate["prompt_cache_gb"] > 8:
            print(f"  - Reduce prompt cache from {args.prompt_cache_gib} to {args.prompt_cache_gib // 2} GiB")
        if args.parallel > 1:
            print(f"  - Reduce parallel streams from {args.parallel} to 1")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
