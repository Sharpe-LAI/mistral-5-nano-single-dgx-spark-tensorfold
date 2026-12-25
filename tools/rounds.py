"""Measure single-stream TensorFold decode from server counters on an idle server."""
import statistics
import urllib.request

import benchmark

FIELDS = ("generation_tokens_total", "request_decode_seconds_sum", "decode_rounds_total",
          "mtp_drafted_total", "mtp_accepted_total", "request_latency_seconds_count")


def snapshot(target):
    headers = benchmark.request_headers(target.api_key, stream=False)
    headers["Accept"] = "text/plain"
    req = urllib.request.Request(target.url.rstrip("/") + "/metrics", headers=headers)
    with urllib.request.urlopen(req, timeout=15) as response:
        return parse(response.read().decode())


def parse(text):
    counters = {}
    for line in text.splitlines():
        if line.startswith("tensorfold:"):
            key, value, *_ = line.removeprefix("tensorfold:").split()
            if key in FIELDS:
                counters[key] = float(value)
    missing = set(FIELDS) - counters.keys()
    if missing:
        raise ValueError(f"Missing TensorFold metrics: {sorted(missing)}")
    return counters


def measure(before, after):
    delta = [after[k] - before[k] for k in FIELDS]
    tokens, seconds, rounds, drafted, accepted, requests = delta
    if requests != 1 or min(delta) < 0 or min(tokens, seconds) == 0 or accepted > drafted:
        raise ValueError("Invalid counters. Use an idle server and avoid restarts during measurement.")
    return (tokens, tokens / seconds, tokens / rounds if rounds else None,
            1000 * seconds / rounds if rounds else None,
            100 * accepted / drafted if drafted else None)


def main():
    args = benchmark.parse_args()
    modes = ["on", "off"] if args.mtp == "both" else [args.mtp]
    print(f"Single stream · {args.label} · temp {args.temperature:g} · top_k {args.top_k} · "
          f"thinking {'off' if args.no_thinking else 'on'} · medians of {args.runs} runs")
    print("| Workload | Draft | Tokens | Decode tok/s | Tok/round | ms/round | Accepted % |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for workload in args.workloads:
        for mode in modes:
            target = benchmark.Target("tensorfold", mode, args.url, args.model, args.api_key)
            benchmark.decode_once(args, 0, target, workload)  # warm up
            rows = []
            for _ in range(args.runs):
                before = snapshot(target)
                benchmark.decode_once(args, 0, target, workload)
                rows.append(measure(before, snapshot(target)))
            values = ["—" if None in col else f"{statistics.median(col):.2f}" for col in zip(*rows)]
            print("| " + " | ".join([workload, mode, *values]) + " |", flush=True)


if __name__ == "__main__":
    main()
