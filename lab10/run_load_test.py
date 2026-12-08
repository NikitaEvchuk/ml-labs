"""Run Locust headless load tests at concurrency [1, 10, 50, 100] against FastAPI."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import httpx

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
RESULTS_PATH = BASE_DIR / "results" / "load_test.json"
CONCURRENCIES = [1, 10, 50, 100]
RUN_TIME = "12s"
HOST = "http://127.0.0.1:8000"


def wait_for_server(timeout_s: float = 20.0) -> None:
    """Wait until GET /health returns HTTP 200 (bypassing any system proxy)."""
    deadline = time.time() + timeout_s
    with httpx.Client(trust_env=False, timeout=2.0) as client:
        while time.time() < deadline:
            try:
                resp = client.get(f"{HOST}/health")
                if resp.status_code == 200:
                    return
            except Exception:
                time.sleep(0.3)
    raise RuntimeError("FastAPI server did not start in time.")


def run_locust_level(users: int, tmp_dir: Path, env: dict) -> dict:
    """Run Locust headless for a given concurrency and parse p50/p95/p99."""
    csv_prefix = tmp_dir / f"stats_u{users}"
    cmd = [
        sys.executable, "-m", "locust",
        "-f", str(BASE_DIR / "locustfile.py"),
        "--headless",
        "--host", HOST,
        "-u", str(users),
        "-r", str(users),
        "-t", RUN_TIME,
        "--csv", str(csv_prefix),
        "--only-summary",
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)

    stats_file = Path(f"{csv_prefix}_stats.csv")
    with stats_file.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Pick the /predict row (or Aggregated fallback)
    row = next((r for r in rows if r["Name"] == "/predict"), rows[-1])
    return {
        "concurrency": users,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "rps": round(float(row["Requests/s"]), 2),
        "p50_ms": float(row["50%"]),
        "p95_ms": float(row["95%"]),
        "p99_ms": float(row["99%"]),
    }


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        env = os.environ.copy()
        # Keep load-test logs separate from the monitoring demo log
        env["LAB10_LOG_PATH"] = str(tmp_dir / "load_requests.jsonl")
        env["PYTHONPATH"] = str(REPO_ROOT)
        # Ensure local HTTP calls to 127.0.0.1 bypass any system proxy
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"

        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "lab10.app:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"],
            cwd=str(REPO_ROOT),
            env=env,
        )
        try:
            wait_for_server()
            results = []
            for users in CONCURRENCIES:
                print(f"\n--- Running Locust with {users} concurrent user(s) for {RUN_TIME} ---")
                res = run_locust_level(users, tmp_dir, env)
                results.append(res)
                print(res)

            RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"\nSaved load test results to {RESULTS_PATH}")
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
