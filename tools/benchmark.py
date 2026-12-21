#!/usr/bin/env python3
"""Benchmark TensorFold decode and prefill and print Markdown tables.

The default workload mirrors the requested report format:
  - decode at concurrency 1, 2, 3, and 4;
  - prefill at 4K, 8K, 16K, 32K, 64K, 128K, and 256K;
  - prose, temperature 1, thinking on, top_k 20.

Only the Python standard library is required. Progress goes to stderr so stdout
contains Markdown that can be pasted directly into README.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request


@dataclass
class Result:
    completion_tokens: int
    prompt_tokens: int
    ttft_seconds: float
    elapsed_seconds: float
    text: str


def request_headers(api_key: str | None, stream: bool = True) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def stream_chat(
    base: str,
    payload: dict,
    api_key: str | None,
    timeout: float,
    expected_prompt_tokens: int = 0,
) -> Result:
    """Run one streaming request and return token counts and TTFT.

    TensorFold normally returns SSE. If a proxy returns a regular JSON response,
    the final response is used as a fallback and TTFT is the total request time.
    """
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=request_headers(api_key),
        method="POST",
    )
    started = time.perf_counter()
    ttft: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    text_parts: list[str] = []

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/event-stream" not in content_type:
                raw = response.read()
                data = json.loads(raw.decode("utf-8"))
                usage = data.get("usage") or {}
                completion_tokens = int(usage.get("completion_tokens") or 0)
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                choices = data.get("choices") or []
                if choices:
                    message = choices[0].get("message") or {}
                    text_parts.append(message.get("content") or "")
                    text_parts.append(message.get("reasoning_content") or "")
                ttft = time.perf_counter() - started
            else:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_text)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage") or {}
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        text_parts.append(piece)
                        if ttft is None:
                            ttft = time.perf_counter() - started
                    if delta.get("tool_calls") and ttft is None:
                        ttft = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    elapsed = time.perf_counter() - started
    if ttft is None:
        ttft = elapsed
    text = "".join(text_parts)
    if completion_tokens <= 0:
        # Some compatible servers omit usage in streams. This fallback is
        # explicitly documented in the generated report.
        completion_tokens = max(1, len(text.split()))
    if prompt_tokens <= 0:
        prompt_tokens = expected_prompt_tokens
    return Result(completion_tokens, prompt_tokens, ttft, elapsed, text)


def payload_for(args: argparse.Namespace, messages: list[dict], max_tokens: int) -> dict:
    thinking = not args.no_thinking
    chat_kwargs: dict[str, object] = {"enable_thinking": thinking}
    if thinking:
        chat_kwargs["reasoning_effort"] = args.reasoning_effort
    return {
        "model": args.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "ignore_eos": True,
        "chat_template_kwargs": chat_kwargs,
    }


def decode_once(args: argparse.Namespace, index: int) -> Result:
    prompt = (
        "Write a concise prose paragraph about unified memory and large "
        f"mixture-of-experts inference. Request {index}."
    )
    return stream_chat(
        args.url.rstrip("/"),
        payload_for(args, [{"role": "user", "content": prompt}], args.max_tokens),
        args.api_key or None,
        args.timeout,
    )


def decode_level(args: argparse.Namespace, concurrency: int) -> tuple[float, float, float]:
    measurements: list[tuple[float, float, float]] = []
    for _ in range(args.runs):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(decode_once, args, index) for index in range(concurrency)]
            results = [future.result() for future in futures]
        wall = time.perf_counter() - started
        aggregate = sum(result.completion_tokens for result in results) / max(wall, 1e-9)
        per_stream = aggregate / concurrency
        ttft_ms = statistics.mean(result.ttft_seconds for result in results) * 1000
        measurements.append((aggregate, per_stream, ttft_ms))
    return tuple(statistics.median(values) for values in zip(*measurements))


def prefill_level(args: argparse.Namespace, target_tokens: int) -> tuple[float, float, int]:
    prompt = " ".join(f"tok{index}" for index in range(target_tokens)) + "\nReply with OK."
    measurements: list[tuple[float, float, int]] = []
    for _ in range(args.runs):
        result = stream_chat(
            args.url.rstrip("/"),
            payload_for(args, [{"role": "user", "content": prompt}], 1),
            args.api_key or None,
            args.timeout,
            expected_prompt_tokens=target_tokens,
        )
        prompt_tokens = result.prompt_tokens or target_tokens
        ttft = max(result.ttft_seconds, 1e-9)
        measurements.append((prompt_tokens / ttft, ttft, prompt_tokens))
    columns = list(zip(*measurements))
    return (
        statistics.median(columns[0]),
        statistics.median(columns[1]),
        int(statistics.median(columns[2])),
    )


def context_label(tokens: int) -> str:
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return f"{tokens:,}"


def render_markdown(
    args: argparse.Namespace,
    decode_rows: list[tuple[int, tuple[float, float, float]]],
    prefill_rows: list[tuple[int, tuple[float, float, int]]],
) -> str:
    thinking = "off" if args.no_thinking else "on"
    lines: list[str] = []
    if decode_rows:
        lines.extend(
            [
                f"## Decode ({args.label}, Prose · temp {args.temperature:g} · thinking {thinking} · top_k {args.top_k})",
                "",
                "| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |",
                "|---:|---:|---:|---:|",
            ]
        )
        for concurrency, (aggregate, per_stream, ttft_ms) in decode_rows:
            lines.append(f"| ×{concurrency} | {aggregate:,.1f} | {per_stream:,.1f} | {ttft_ms:,.0f} ms |")

    if prefill_rows:
        lines.extend(
            [
                "",
                f"## Prefill ({args.label})",
                "",
                "| Context | Prefill tok/s | TTFT | Prompt tokens |",
                "|---:|---:|---:|---:|",
            ]
        )
        for target, (rate, ttft, prompt_tokens) in prefill_rows:
            lines.append(
                f"| {context_label(target)} | {rate:,.1f} | {ttft:.2f} s | {prompt_tokens:,} |"
            )

    lines.extend(
        [
            "",
            "Measured with `tools/benchmark.py`. Aggregate is total completion tokens divided by wall time; "
            "per-stream is aggregate divided by concurrency; TTFT is the mean time to the first streamed "
            "content/reasoning token. Prefill tok/s is prompt tokens divided by TTFT. Results use the median "
            "of `--runs`. If usage is omitted by a compatible server, whitespace token count is a fallback.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:18300"))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "nemochonk-nano-95b"))
    parser.add_argument("--label", default="Mistral 5 Nano", help="Model name used in report headings")
    parser.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY"))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=[4096, 8192, 16384, 32768, 65536, 131072, 262144],
    )
    parser.add_argument("--runs", type=int, default=1, help="Number of repetitions; report the median")
    parser.add_argument("--max-tokens", type=int, default=256, help="Decode completion-token limit")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="high")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--timeout", type=float, default=600, help="Per-request timeout in seconds")
    args = parser.parse_args()
    if args.runs < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--runs, --max-tokens, and --timeout must be positive")
    if any(value < 1 for value in args.concurrency + args.contexts):
        parser.error("concurrency and context values must be positive")
    if args.skip_decode and args.skip_prefill:
        parser.error("choose at least one of decode or prefill")
    return args


def main() -> int:
    args = parse_args()
    decode_rows: list[tuple[int, tuple[float, float, float]]] = []
    prefill_rows: list[tuple[int, tuple[float, float, int]]] = []
    try:
        if not args.skip_decode:
            for concurrency in args.concurrency:
                print(f"Benchmarking decode ×{concurrency}...", file=sys.stderr)
                decode_rows.append((concurrency, decode_level(args, concurrency)))
        if not args.skip_prefill:
            for target in args.contexts:
                print(f"Benchmarking prefill {context_label(target)}...", file=sys.stderr)
                prefill_rows.append((target, prefill_level(args, target)))
    except (urllib.error.URLError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(render_markdown(args, decode_rows, prefill_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
