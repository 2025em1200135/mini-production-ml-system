"""Latency and throughput benchmark.

Starts the API locally, sends repeated /predict requests, then times batch scoring.
Run from the repo root:  python -m serving.benchmark
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from serving.inference import Scorer
from src.config import FEATURES, PROCESSED_DIR, REPORT_DIR, ROOT

PORT = 8765
URL = "http://127.0.0.1:" + str(PORT)
N_WARMUP = 50
N_REQUESTS = 2000
N_CONCURRENT_REQUESTS = 2000
N_THREADS = 8


def start_server():
    cmd = [sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(PORT),
           "--no-access-log", "--log-level", "warning"]
    process = subprocess.Popen(cmd, cwd=ROOT)
    for _ in range(60):
        try:
            if httpx.get(URL + "/health", timeout=1).status_code == 200:
                return process
        except httpx.HTTPError:
            time.sleep(0.5)
    process.kill()
    raise RuntimeError("Server did not start")


def make_payloads(test, n):
    rows = test.sample(n, random_state=1)
    payloads = []
    for tid, row in rows.iterrows():
        payload = {name: float(row[name]) for name in FEATURES}
        payload["transaction_id"] = str(tid)
        payloads.append(payload)
    return payloads


def percentiles(latencies_ms):
    return {"mean_ms": round(float(np.mean(latencies_ms)), 2),
            "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
            "max_ms": round(float(np.max(latencies_ms)), 2)}


def timed_post(client, payload):
    start = time.perf_counter()
    response = client.post(URL + "/predict", json=payload)
    return (time.perf_counter() - start) * 1000, response.status_code


def benchmark_api(payloads):
    results = {}
    with httpx.Client(timeout=10) as client:
        for p in payloads[:N_WARMUP]:
            client.post(URL + "/predict", json=p)

        # Sequential requests: one client, one request at a time
        latencies, errors = [], 0
        start = time.perf_counter()
        for i in range(N_REQUESTS):
            ms, status = timed_post(client, payloads[i % len(payloads)])
            latencies.append(ms)
            errors += status != 200
        total = time.perf_counter() - start
        results["sequential"] = {"requests": N_REQUESTS, "errors": int(errors),
                                 "requests_per_sec": round(N_REQUESTS / total, 1),
                                 **percentiles(latencies)}

    # Concurrent requests: several clients at the same time
    def worker(chunk):
        out = []
        with httpx.Client(timeout=30) as client:
            for p in chunk:
                out.append(timed_post(client, p))
        return out

    per_thread = N_CONCURRENT_REQUESTS // N_THREADS
    chunks = [[payloads[(t * per_thread + i) % len(payloads)] for i in range(per_thread)]
              for t in range(N_THREADS)]
    start = time.perf_counter()
    with ThreadPoolExecutor(N_THREADS) as pool:
        outputs = [item for part in pool.map(worker, chunks) for item in part]
    total = time.perf_counter() - start
    latencies = [ms for ms, _ in outputs]
    errors = sum(status != 200 for _, status in outputs)
    results["concurrent_" + str(N_THREADS) + "_clients"] = {
        "requests": len(outputs), "errors": int(errors),
        "requests_per_sec": round(len(outputs) / total, 1), **percentiles(latencies)}
    return results


def benchmark_batch(test):
    scorer = Scorer()
    results = {}
    for size in [1000, 10000, len(test)]:
        data = test.sample(size, random_state=2) if size < len(test) else test
        times = []
        for _ in range(5):
            start = time.perf_counter()
            scorer.score(data)
            times.append(time.perf_counter() - start)
        best = min(times)
        results["rows_" + str(size)] = {"seconds": round(best, 3),
                                        "records_per_sec": int(size / best)}
    return results


def benchmark_batch_cli(test):
    """End-to-end CLI run including file reading, scoring and writing."""
    input_path = PROCESSED_DIR / "test.csv"
    output_path = PROCESSED_DIR / "benchmark_predictions.csv"
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", "serving.predict_batch", "--input", str(input_path),
                    "--output", str(output_path)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seconds = time.perf_counter() - start
    return {"rows": len(test), "seconds_incl_startup": round(seconds, 2),
            "records_per_sec": int(len(test) / seconds)}


def main():
    test = pd.read_csv(PROCESSED_DIR / "test.csv", index_col="transaction_id")
    payloads = make_payloads(test, 500)

    server = start_server()
    try:
        api_results = benchmark_api(payloads)
    finally:
        server.terminate()

    results = {"api": api_results, "batch_in_memory": benchmark_batch(test),
               "batch_cli_end_to_end": benchmark_batch_cli(test)}
    REPORT_DIR.mkdir(exist_ok=True)
    with open(REPORT_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
