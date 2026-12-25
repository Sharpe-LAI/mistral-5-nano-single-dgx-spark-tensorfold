"""Run the actual overnight controller against a local HTTP server and stub launchers."""
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        srv = self.server
        self.send(f"""tensorfold:generation_tokens_total {srv.tokens}
tensorfold:request_decode_seconds_sum {srv.seconds}
tensorfold:decode_rounds_total {srv.calls * 2}
tensorfold:mtp_drafted_total {srv.calls * 5}
tensorfold:mtp_accepted_total {srv.calls * 2}
tensorfold:request_latency_seconds_count {srv.calls}
""")

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer test-key":
            self.send_error(401)
            return
        srv = self.server
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = (srv.root / "current").read_text().strip()
        text = "sample"
        if mode == "mtp 0" and payload["draft"] and (srv.root / "fail").exists():
            text = "mismatch"
        n = payload["max_tokens"]
        if mode == "0 0" and payload.get("stream"):
            n -= 1
        srv.tokens += n
        srv.seconds += 0.5 if payload["temperature"] == 0 else 1
        srv.calls += 1
        self.send(json.dumps({"choices": [{"message": {"content": text}}]}))


class Overnight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.latest = self.root / "overnight-runs/latest"
        for name in ("scripts/overnight.sh", "scripts/config.sh", "tools/overnight.py",
                     "tools/benchmark.py", "tools/rounds.py", "tools/check.py"):
            (self.root / name).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        self.stub("scripts/prepare.sh", "echo build >> builds")
        self.stub("docker", 'echo "$@" >> probes')
        self.stub("start.sh", '''echo "$DRAFTS $GB10_PHASE2" > current
cat current >> starts
if [[ -f wait-for-stop ]]; then rm wait-for-stop; sleep 40; fi''')
        self.server = HTTPServer(("127.0.0.1", 0), Endpoint)
        self.server.root = self.root
        self.server.calls = self.server.tokens = self.server.seconds = 0
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        (self.root / "model-config.env").write_text(
            f"HOST=127.0.0.1\nPORT={self.server.server_port}\nTENSORFOLD_API_KEY=test-key\n")

    def stub(self, name, body):
        script = self.root / name
        script.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        script.chmod(0o755)

    def cli(self, *args):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root))
        return subprocess.run(["./scripts/overnight.sh", *args], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=30)

    def test_sweep_and_resume(self):
        dry = self.cli("--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("32 profiles", dry.stdout)
        self.assertFalse(self.latest.exists())
        (self.root / "fail").touch()
        first = self.cli("--runs", "1", "--tokens", "32")
        self.assertEqual(first.returncode, 1, first.stderr)
        self.assertIn("greedy parity failed", first.stdout)
        self.assertEqual(len((self.root / "probes").read_text().splitlines()), 2)
        self.assertEqual(len((self.root / "builds").read_text().splitlines()), 5)
        self.assertEqual((self.root / "current").read_text().strip(), "dflash2 0")
        with (self.latest / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 31 * 2 * 2)
        self.assertEqual({r["decode_tps"] for r in rows if r["rankable"] == "True"}, {"32.0", "64.0"})
        self.assertTrue(all(r["rankable"] == "False" for r in rows if r["profile"] == "serial"))
        for path in self.latest.iterdir():
            self.assertNotIn("test-key", path.read_text())
        (self.root / "fail").unlink()
        second = self.cli("--resume")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len((self.root / "starts").read_text().splitlines()), 33 + 2)
        summary = (self.latest / "summary.md").read_text()
        self.assertIn("| mtp-stock | 32.00 | 32.00 | 32.00 |", summary)
        self.assertEqual(summary.count("— done"), 32)

    def test_background_lock_and_stop(self):
        (self.root / "wait-for-stop").touch()
        result = self.cli("--background", "--runs", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        for _ in range(100):
            if not (self.root / "wait-for-stop").exists():
                break
            time.sleep(0.05)
        try:
            self.assertIn("already active", self.cli().stderr)
        finally:
            self.assertEqual(self.cli("--stop").returncode, 0)
        for _ in range(150):
            log = (self.latest / "run.log").read_text()
            if "Finished" in log:
                break
            time.sleep(0.05)
        self.assertIn("Stock DFlash2 online", log)
        self.assertIn("Finished INCOMPLETE", log)
        self.assertEqual((self.root / "starts").read_text().splitlines(), ["dflash2 0"] * 2)
