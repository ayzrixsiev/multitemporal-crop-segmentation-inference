"""Send many requests to a running viewer at once and report what happened.

Not upstream. Start the server first, then in a second terminal:

    uv run python tools/stress_test.py                  # 1, 4, 8 and 16 users
    uv run python tools/stress_test.py --users 8 --requests 24

Open http://127.0.0.1:8000/telemetry next to it to watch the line form.

"Users" are people who click at the same moment. The model answers one of them
at a time, so with more users each person waits longer, but nobody gets an error.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from webapp.telemetry import percentile  # noqa: E402


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as res:
        return json.load(res)


def ask(base, sample):
    """One prediction. Returns (status code, seconds)."""
    body = urllib.parse.urlencode({"sample": sample}).encode()
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(base + "/api/predict", body, timeout=300) as res:
            res.read()
            status = res.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    except OSError:
        status = 0  # no answer at all
    return status, time.perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--users", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--requests", type=int, default=16, help="Requests per round")
    args = p.parse_args()

    try:
        files = [s["file"] for s in get_json(args.url + "/api/samples")["samples"]]
    except OSError as exc:
        sys.exit("No server at {} ({}). Start webapp/server.py first.".format(args.url, exc))
    if not files:
        sys.exit("The server has no samples to run.")

    ask(args.url, files[0])  # the first run is always slower; do not count it
    print("users   worked   typical   slowest   requests per second")
    failed = 0
    for users in args.users:
        jobs = [files[i % len(files)] for i in range(args.requests)]
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            answers = list(pool.map(lambda f: ask(args.url, f), jobs))
        total = time.perf_counter() - start
        good = [sec for status, sec in answers if status == 200]
        failed += len(answers) - len(good)
        print(
            "{:5d}  {:3d}/{:<3d}  {:>7}  {:>8}   {:.2f}".format(
                users, len(good), len(answers),
                "{:.2f}s".format(percentile(good, 50)) if good else "-",
                "{:.2f}s".format(max(good)) if good else "-",
                len(good) / total,
            )
        )

    t = get_json(args.url + "/api/telemetry")
    print(
        "\nserver says: {} requests, {} errors, longest line {}, "
        "graphics memory {} MB, main memory {} MB".format(
            t["requests"], t["errors"], t["waiting_most"], t["gpu_peak_mb"], t["ram_mb"]
        )
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
