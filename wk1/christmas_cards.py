"""Homework 1: 10 Christmas cards on a Sana Endpoint, with timings and cost.

Generation timing is measured automatically. Endpoint Created/RUNNING times
come from the console: set CREATED_AT / RUNNING_AT (HH:MM:SS) or type them in.

    export SANA_URL="https://<your-endpoint-url>"
    export SANA_TOKEN="<your-token>"              # never commit or post this
    export PRICE_PER_HOUR="0.75"                  # preemptible L40S price at run time
    export CREATED_AT="14:02:10" RUNNING_AT="14:05:42"  # optional, from the console
    uv run wk1/christmas_cards.py
"""

import base64
import json
import os
import statistics
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

URL = os.environ["SANA_URL"].rstrip("/")
HEADERS = {"Authorization": f"Bearer {os.environ['SANA_TOKEN']}"}
SIZE = "1024x1024"  # each side must be a multiple of 32
N_PROJECT = 1000
READY_TIMEOUT_S = 30 * 60  # give up waiting so a dead endpoint doesn't bill forever
OUT = Path("runs/christmas")
OUT.mkdir(parents=True, exist_ok=True)

BASE = (
    "festive Christmas greeting card illustration, cozy watercolor style, "
    "warm golden light, soft snow, red and green palette, no text"
)
SCENES = [
    "a snow-covered cottage with glowing windows at night",
    "a decorated Christmas tree by a crackling fireplace",
    "a red fox in a knitted scarf in a snowy pine forest",
    "Santa's sleigh flying over a sleeping village under the moon",
    "gingerbread house with candy canes and icing snow",
    "two mugs of hot cocoa with marshmallows on a frosty windowsill",
    "a snowman with a top hat and carrot nose waving",
    "a wreath of holly and pinecones on a blue front door",
    "children ice skating on a frozen lake with lanterns",
    "a robin perched on a snowy branch with red berries",
]


def wait_until_ready(t_start):
    """Poll /v1/models until the model answers. Returns (model_id, seconds)."""
    while time.time() - t_start < READY_TIMEOUT_S:
        try:
            r = requests.get(f"{URL}/v1/models", headers=HEADERS, timeout=10)
            data = r.json().get("data") if r.ok else None
            if data:
                return data[0]["id"], time.time() - t_start
        except (requests.RequestException, ValueError) as e:
            print(f"  not ready: {type(e).__name__}: {e}")
        time.sleep(2)
    raise SystemExit(
        f"Model not ready after {READY_TIMEOUT_S}s. STOP OR DELETE THE ENDPOINT."
    )


def clock_to_epoch(hhmmss):
    """Most recent past occurrence of a local HH:MM:SS (handles runs past midnight)."""
    now = datetime.now()
    t = datetime.combine(now.date(), datetime.strptime(hhmmss, "%H:%M:%S").time())
    if t > now:
        t -= timedelta(days=1)
    return t.timestamp()


def main():
    t_script = time.time()
    print("Waiting for the model to answer on /v1/models ...")
    model, _ = wait_until_ready(t_script)
    t_ready = time.time()
    print(f"Ready: {model}")

    times = []
    for i, scene in enumerate(SCENES, 1):
        prompt = f"{BASE}, {scene}"
        t0 = time.time()
        r = requests.post(
            f"{URL}/v1/images/generations",
            headers=HEADERS,
            json={
                "model": model,
                "prompt": prompt,
                "size": SIZE,
                "response_format": "b64_json",
            },
            timeout=300,
        )
        r.raise_for_status()
        dt = time.time() - t0
        (OUT / f"card-{i:02d}.png").write_bytes(
            base64.b64decode(r.json()["data"][0]["b64_json"])
        )
        times.append(dt)
        print(f"card {i:2d}: {dt:6.2f} s  {scene}")

    print("\nAll 10 saved. STOP OR DELETE THE ENDPOINT NOW in the console.\n")

    created = os.environ.get("CREATED_AT") or input(
        "Console 'Created' time (HH:MM:SS): "
    )
    running = os.environ.get("RUNNING_AT") or input(
        "Console 'RUNNING' time (HH:MM:SS): "
    )

    price_h = float(
        os.environ.get("PRICE_PER_HOUR") or input("Price per hour paid (USD): ")
    )

    startup = clock_to_epoch(running) - clock_to_epoch(created)
    load = t_ready - clock_to_epoch(running)
    median = statistics.median(times)
    per_s = price_h / 3600

    fixed = (startup + load) * per_s  # F
    per_asset = median * per_s  # c
    projected = fixed / N_PROJECT + per_asset  # F/N + c

    metrics = {
        "model": model,
        "size": SIZE,
        "price_per_hour": price_h,
        "startup_s": round(startup, 1),
        "model_load_s": round(load, 1),
        "generation_s": [round(t, 2) for t in times],
        "median_generation_s": round(median, 2),
        "fixed_cost_per_run_usd": round(fixed, 4),
        "cost_per_asset_usd": round(per_asset, 6),
        f"projected_cost_per_asset_N{N_PROJECT}_usd": round(projected, 6),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
