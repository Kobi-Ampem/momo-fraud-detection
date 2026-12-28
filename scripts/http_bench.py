"""Experiment 7b: latency of POST /v1/score over HTTP, from concurrent keep-alive clients.

python scripts/http_bench.py http://127.0.0.1:8000 [clients] [requests per client]
"""
import http.client
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent


def main():
    url = urlparse(sys.argv[1])
    clients = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    bodies = [json.dumps(c["event"]) for c in json.loads((ROOT / "model/parity.json").read_text())["cases"]]
    lat, lock = [], threading.Lock()

    def run(k):
        conn = http.client.HTTPConnection(url.hostname, url.port)
        mine = []
        for i in range(per):
            body = bodies[(k * per + i) % len(bodies)]
            t = time.perf_counter()
            conn.request("POST", "/v1/score", body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            mine.append(time.perf_counter() - t)
            assert r.status == 200, r.status
        with lock:
            lat.extend(mine)

    start = time.perf_counter()
    threads = [threading.Thread(target=run, args=(k,)) for k in range(clients)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    took = time.perf_counter() - start
    lat.sort()
    q = lambda p: lat[int(p * (len(lat) - 1))] * 1000
    print(f"| {clients} | {len(lat):,} | {len(lat) / took:,.0f} | {q(.5):.2f} | {q(.95):.2f} | {q(.99):.2f} | {q(1):.2f} |")


if __name__ == "__main__":
    main()
