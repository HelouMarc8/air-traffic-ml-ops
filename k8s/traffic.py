#!/usr/bin/env python3
"""Send test traffic to POST /predict, to practise reading the dashboard and the logs.

    baseline  valid requests, 2 per second
    mixed     the same, but one in four leaves out the counts: rejected with 422
    slow      valid requests from many clients at once: answered with 200, but slowly

Usage: python3 k8s/traffic.py baseline     (needs the port-forward of service/forecast on 8080)

Standard library only. Prints the number of answers, the response time and one request ID per
status; look that ID up in the logs of the forecast pods.
"""

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

VALID = {"time": "2026-12-18T19:45:00Z", "airborne": [609, 581, 565, 542, 556]}
WITHOUT_COUNTS = {"time": VALID["time"]}


def send(url: str, payload: dict) -> tuple[str, str, float]:
    """Status, request ID and seconds. The status is an error name if there was no answer."""
    request = urllib.request.Request(  # noqa: S310 (always http://127.0.0.1)
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            response.read()
            status, headers = str(response.status), response.headers
    except urllib.error.HTTPError as error:
        status, headers = str(error.code), error.headers
    except OSError as error:
        return type(error).__name__, "-", time.perf_counter() - start
    return status, headers.get("X-Request-ID", "-"), time.perf_counter() - start


def steady(url: str, seconds: float, rate: float, invalid_every: int | None) -> list:
    """Send at a fixed rate, whether or not earlier requests have been answered."""
    with ThreadPoolExecutor(max_workers=32) as pool:
        answers, start = [], time.monotonic()
        for i in range(int(seconds * rate)):
            time.sleep(max(0, start + i / rate - time.monotonic()))
            invalid = invalid_every and i % invalid_every == invalid_every - 1
            answers.append(pool.submit(send, url, WITHOUT_COUNTS if invalid else VALID))
        return [answer.result() for answer in answers]


def crowd(url: str, seconds: float, clients: int) -> list:
    """Each client sends its next request as soon as the previous one is answered."""
    answers, end = [], time.monotonic() + seconds

    def client():
        while time.monotonic() < end:
            answers.append(send(url, VALID))
            if answers[-1][1] == "-":
                time.sleep(1)  # no answer: do not spin

    threads = [threading.Thread(target=client) for _ in range(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=["baseline", "mixed", "slow"])
    parser.add_argument("--seconds", type=float, default=75)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--rate", type=float, default=2, help="requests per second (not for slow)")
    parser.add_argument("--clients", type=int, default=12, help="clients at once (slow only)")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/predict"

    print(f"{args.phase}: started {datetime.now():%H:%M:%S}, {args.seconds:g} s", flush=True)
    if args.phase == "slow":
        answers = crowd(url, args.seconds, args.clients)
    else:
        answers = steady(url, args.seconds, args.rate, 4 if args.phase == "mixed" else None)
    print(f"{args.phase}: ended {datetime.now():%H:%M:%S}, {len(answers)} requests")

    for status in sorted({answer[0] for answer in answers}):
        same = sorted((a for a in answers if a[0] == status), key=lambda answer: answer[2])
        median = statistics.median(answer[2] for answer in same) * 1000
        share = 100 * len(same) / len(answers)
        example = same[len(same) // 2][1]  # a typical one, not the fastest or the slowest
        print(
            f"  {status}: {len(same)} ({share:.0f}%), median {median:.0f} ms, request ID {example}"
        )


if __name__ == "__main__":
    main()
