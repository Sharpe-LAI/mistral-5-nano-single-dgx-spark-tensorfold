"""Unattended GB10 decode comparisons. Use scripts/overnight.sh --help."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import benchmark
import check
import rounds

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "overnight-runs"
METRICS = ("tokens", "decode_tps", "tokens_per_round", "ms_per_round", "accepted_pct", "ttft_ms")
WORKLOADS = ("prose", "python")


def profiles():
    """Each entry is a complete override of the switches varied in this sweep."""
    result = {}

    def add(draft, variant="stock", *, phase=0, nodes=0, vocab=65536,
            gdp=False, tc=False, moe=False, overlap=False, sparse=False):
        name = "serial" if draft == "0" else f"{draft}-{variant}"
        if nodes:
            name += f"-{vocab // 1024}k-{nodes}n"
        assert name not in result
        flags = dict(MTP=1, SHORTLIST=1, GRAPHS=1, MX8_TRUNK=0, MX8_HEAD=0,
                     DECODE_OVERLAP=overlap, SPARSE_W2=sparse, MX8_GDP=gdp or tc,
                     TC_GDP=tc, TC_MOE=moe)
        if nodes:
            flags.update(DF2_SHORTLIST_VOCAB=vocab, DF2_MAX_NODES=nodes)
        result[name] = dict(
            DRAFTS=draft, PARALLEL="1", GB10_PHASE2=str(int(phase >= 2)),
            GB10_PHASE3=str(int(phase == 3)), DF2_TUNE=str(int(bool(nodes))),
            **{"TF_NEMOCHONK_" + k: str(int(v)) for k, v in flags.items()})

    add("dflash2")
    add("mtp")
    add("0")
    # Put the most useful comparisons first when the time budget is short.
    for draft in ("dflash2", "mtp"):
        add(draft, "gdp-weights", phase=2, gdp=True)
        add(draft, "tc-gdp", phase=3, tc=True)
        add(draft, "tc-moe", phase=3, moe=True)
        add(draft, "tc-both", phase=3, tc=True, moe=True)
        add(draft, "tc-overlap", phase=3, tc=True, moe=True, overlap=True)
    for n in (3, 5, 7, 15):
        for v in (65536, 32768):
            if (n, v) != (15, 65536):
                add("dflash2", "tree", nodes=n, vocab=v)
    for draft in ("dflash2", "mtp"):
        add(draft, "overlap", phase=2, overlap=True)
        add(draft, "sparse-overlap", phase=2, sparse=True, overlap=True)
        add(draft, "gdp-overlap", phase=2, gdp=True, overlap=True)
    for n in (3, 5, 7):
        for v in (65536, 32768):
            add("dflash2", "tc-both", phase=3, tc=True, moe=True, nodes=n, vocab=v)
    return result


def config(env):
    # Read the launcher settings over a pipe. Never persist the key in the plan.
    script = r'''
set -eu
source scripts/config.sh
printf '%s\0' "$HOST" "$PORT" "$SERVED_NAME" "$IMAGE" "$API_KEY_FILE" "${TENSORFOLD_API_KEY:-}" \
  "$TF_REF" "$MODEL_REVISION" "$DRAFTER_REVISION" "$CONTEXT" "$PROMPT_CACHE_GIB" "$CONTAINER_NAME"
'''
    raw = subprocess.check_output(["bash", "-c", script], env=env, cwd=ROOT, timeout=15)
    keys = "host port model image key_file key tf_ref checkpoint drafter context cache container"
    return dict(zip(keys.split(), raw.decode().split("\0")))


def target_for(cfg, draft):
    host = cfg["host"]
    key = cfg["key"]
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
        if not key:
            key = Path(cfg["key_file"]).read_text().strip()
    if ":" in host:
        host = f"[{host}]"
    mode = "off" if draft == "0" else "on"
    return benchmark.Target("tensorfold", mode, f"http://{host}:{cfg['port']}", cfg["model"], key or None)


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def median(values):
    return None if None in values else statistics.median(values)


def summarize(rows):
    return {key: median([row[key] for row in rows]) for key in METRICS}


def report(folder, plan, data):
    """Rank complete pairs only, with the same token budget and sampling."""
    tmp = folder / "results.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["profile", "temperature", "workload", "runs",
                                                      *METRICS, "rankable"])
        writer.writeheader()
        for name, item in data.items():
            for temp, workloads in item["results"].items():
                for workload, rows in workloads.items():
                    if rows:
                        writer.writerow(dict(profile=name, temperature=temp, workload=workload,
                                             runs=len(rows), **summarize(rows),
                                             rankable=eligible(workloads, plan)))
    tmp.replace(folder / "results.csv")
    lines = ["# GB10 decode", "", f"{plan['runs']} repetitions per workload · {plan['tokens']} tokens · "
             "top_k 20 · thinking off · one stream", "",
             "Throughput in tokens/s. Score is the harmonic mean of the two medians. "
             "Only complete, full-length pairs are ranked. MXFP8 may change output.", ""]
    for temp in plan["temperatures"]:
        scores = []
        for name, entry in data.items():
            groups = entry["results"].get(str(temp), {})
            if eligible(groups, plan):
                a, b = [summarize(groups[w])["decode_tps"] for w in WORKLOADS]
                scores.append((statistics.harmonic_mean([a, b]), name, a, b))
        scores.sort(reverse=True)
        lines.extend([f"## Temperature {temp:g}", ""])
        if scores:
            for i, workload in enumerate(WORKLOADS, 2):
                winner = max(scores, key=lambda row: row[i])
                lines.append(f"- Best {workload} **{winner[1]}** ({winner[i]:.2f})")
            baseline = next((row[0] for row in scores if row[1] == "dflash2-stock"), None)
            lines.extend(["", "| Profile | Prose | Python | Score | vs stock DFlash2 | MXFP8 |",
                          "|---|---:|---:|---:|---:|---|"])
            for score, name, a, b in scores:
                flags = plan["profiles"][name]
                mx8 = flags["TF_NEMOCHONK_MX8_GDP"] == "1" or flags["TF_NEMOCHONK_TC_MOE"] == "1"
                delta = f"{score / baseline - 1:+.1%}" if baseline else "—"
                lines.append(f"| {name} | {a:.2f} | {b:.2f} | {score:.2f} | {delta} | {'yes' if mx8 else 'no'} |")
        lines.append("")
    lines.extend(["## Progress", ""])
    lines.extend(f"- {name} — {item['status']}" for name, item in data.items())
    atomic(folder / "summary.md", "\n".join(lines) + "\n")


def eligible(groups, plan):
    return all(len(groups.get(w, [])) == plan["runs"] and
               all(row["tokens"] == plan["tokens"] for row in groups[w]) for w in WORKLOADS)


class StopRun(Exception):
    pass


def command(argv, env, log, timeout, guard=None):
    # Kill the shell and its children together on timeout, including health polling.
    with subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True, stdin=subprocess.DEVNULL) as p:
        try:
            end = time.monotonic() + timeout
            while True:
                if guard:
                    guard()
                try:
                    rc = p.wait(min(3, max(0, end - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= end:
                        raise subprocess.TimeoutExpired(argv, timeout)
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            raise
        if rc:
            raise subprocess.CalledProcessError(rc, argv)


def run(folder, plan, hours, background=False):
    state = folder / "progress.json"
    data = json.loads(state.read_text()) if state.exists() else {}
    deadline = time.monotonic() + hours * 3600
    ready = {}
    changed = False
    interrupted = False
    log = (folder / "run.log").open("a", buffering=1)

    def note(message):
        line = f"{datetime.now():%F %T}  {message}"
        print(line, file=log)
        if not background:
            print(line, flush=True)

    def save():
        atomic(state, json.dumps(data, indent=2, allow_nan=False))
        report(folder, plan, data)

    def guard():
        if (folder / "STOP").exists() or time.monotonic() >= deadline:
            raise StopRun("stop requested or time budget reached")

    def stop(signum, frame):
        raise StopRun(f"signal {signum}")

    def setup(env, image):
        if image not in ready:
            note(f"Preparing {image}")
            ready[image] = False
            command(["./scripts/prepare.sh", "--image-only"], env, log, 5400, guard)
            if env["GB10_PHASE3"] == "1":
                command(["docker", "run", "--rm", "--gpus", "all", "--entrypoint",
                         "/opt/tensorfold/native/bin/check-phase3", image], env, log, 180, guard)
            ready[image] = True
        if not ready[image]:
            raise RuntimeError("image build or device check failed earlier")

    def measure(name, env, entry):
        nonlocal changed
        cfg = config(env)
        setup(env, cfg["image"])
        guard()
        changed = True
        command(["./start.sh", "restart"], env, log, 1200, guard)
        target = target_for(cfg, env["DRAFTS"])
        guard()
        plain = check.post(target.url, target.model, False, 64, target.api_key)
        if not plain.strip():
            raise ValueError("empty greedy answer")
        if target.mode == "on":
            guard()
            if check.post(target.url, target.model, True, 64, target.api_key) != plain:
                raise ValueError("greedy parity failed")
        note(f"{name} passed greedy check")
        for temp in plan["temperatures"]:
            args = argparse.Namespace(temperature=temp, top_p=1.0, top_k=20, no_thinking=True,
                                      max_tokens=plan["tokens"], timeout=120)
            groups = entry["results"].setdefault(str(temp), {})
            for workload in WORKLOADS:
                guard()
                rows = groups.setdefault(workload, [])
                benchmark.decode_once(args, 0, target, workload)  # warm up
                for _ in range(plan["runs"]):
                    guard()
                    before = rounds.snapshot(target)
                    result = benchmark.decode_once(args, 0, target, workload)
                    after = rounds.snapshot(target)
                    values = rounds.measure(before, after)
                    if any(v is not None and not math.isfinite(v) for v in values):
                        raise ValueError("non-finite server counters")
                    rows.append(dict(zip(METRICS, (*values, result.ttft_seconds * 1000))))
                    atomic(state, json.dumps(data, allow_nan=False))
                stats = summarize(rows)
                note(f"{name} temp={temp:g} {workload} {stats['decode_tps']:.2f} tok/s "
                     f"TTFT={stats['ttft_ms']:.0f} ms")
                save()
            if not eligible(groups, plan):
                note(f"{name} temp={temp:g} short output, excluded from ranking")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    base = dict(os.environ, PREPARE="auto", FOREGROUND="0", DRY_RUN="0", WAIT_TIMEOUT="600")
    note(f"Starting {len(plan['profiles'])} profiles, budget {hours:g} h")
    try:
        for index, (name, flags) in enumerate(plan["profiles"].items(), 1):
            if data.get(name, {}).get("status") == "done":
                continue
            guard()
            note(f"[{index}/{len(plan['profiles'])}] {name}")
            entry = data[name] = {"status": "running", "results": {}}
            save()
            try:
                measure(name, dict(base, **flags), entry)
                entry["status"] = "done"
            except StopRun:
                entry["status"] = "interrupted"
                raise
            except Exception as exc:
                entry["status"] = f"failed ({type(exc).__name__})"
                note(f"FAIL {name}: {exc}")
            save()
    except StopRun as exc:
        interrupted = True
        note(f"Stopping: {exc}")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if changed:
            note("Restoring stock DFlash2")
            try:
                command(["./start.sh", "restart"], dict(base, **plan["profiles"]["dflash2-stock"]), log, 1200)
                note("Stock DFlash2 online")
            except Exception as exc:
                interrupted = True
                note(f"RESTORE FAILED: {exc}")
        save()
        failures = sum(item["status"] != "done" for item in data.values())
        status = "INCOMPLETE" if interrupted or failures else "OK"
        note(f"Finished {status}. {len(data) - failures} complete, {failures} failed or interrupted, "
             f"{len(plan['profiles']) - len(data)} pending.")
        log.close()
    return int(interrupted or failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="show profiles without Docker or writes")
    action.add_argument("--resume", action="store_true", help="retry incomplete profiles from latest run")
    action.add_argument("--stop", action="store_true", help="request graceful stop and return to stock DFlash2")
    parser.add_argument("--background", action="store_true", help="detach from terminal and log to run.log")
    parser.add_argument("--hours", type=float, default=8, help="time budget before cleanup (default 8)")
    parser.add_argument("--runs", type=int, default=5, help="repetitions after warmup")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--temperatures", nargs="+", type=float, default=[1.0, 0.0])
    args = parser.parse_args()
    if not 0 < args.hours < math.inf or args.runs < 1 or args.tokens < 2:
        parser.error("hours and runs must be positive, tokens must be at least 2")
    if any(not 0 <= t <= 2 for t in args.temperatures) or len(set(args.temperatures)) != len(args.temperatures):
        parser.error("use distinct temperatures between 0 and 2")
    matrix = profiles()
    if args.dry_run or (os.environ.get("DRY_RUN") == "1" and not args.stop):
        print(f"{len(matrix)} profiles, {args.runs} runs, {args.tokens} tokens, temperatures {args.temperatures}")
        for i, (name, flags) in enumerate(matrix.items(), 1):
            print(f"{i:2}  {name:32} {config(dict(os.environ, **flags))['image']}")
        return 0
    os.umask(0o077)
    RUNS.mkdir(exist_ok=True)
    latest = RUNS / "latest"
    with (RUNS / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.stop and latest.is_dir():
                (latest / "STOP").touch()
                print("Stop requested. Check run.log for stock DFlash2 startup.")
                return 0
            parser.error("an overnight run is already active")
        if args.stop:
            parser.error("no overnight run is active")
        cfg = config(dict(os.environ, **matrix["dflash2-stock"]))
        server = {k: cfg[k] for k in ("tf_ref", "checkpoint", "drafter", "model", "context", "cache", "container")}
        plan = dict(profiles=matrix, runs=args.runs, tokens=args.tokens, temperatures=args.temperatures,
                    server=server)
        if args.resume:
            if not latest.is_dir():
                parser.error("no run to resume")
            folder = latest.resolve()
            saved = json.loads((folder / "plan.json").read_text())
            if saved["profiles"] != matrix or saved["server"] != server:
                parser.error("configuration changed, start a new comparison")
            plan = saved
            (folder / "STOP").unlink(missing_ok=True)
        else:
            folder = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder.mkdir()
            atomic(folder / "plan.json", json.dumps(plan, indent=2))
            link = RUNS / f".latest-{os.getpid()}"
            link.symlink_to(folder.name)
            link.replace(latest)
        print(f"Results: {folder}", flush=True)
        if args.background:
            (folder / "run.log").touch()
            pid = os.fork()
            if pid:
                print(f"Started PID {pid}. Follow with tail -f overnight-runs/latest/run.log")
                return 0
            os.setsid()
            with (folder / "run.log").open("a") as out:
                os.dup2(out.fileno(), 1)
                os.dup2(out.fileno(), 2)
        return run(folder, plan, args.hours, args.background)


if __name__ == "__main__":
    sys.exit(main())
