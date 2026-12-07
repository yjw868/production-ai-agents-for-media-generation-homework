# Week 1: Christmas cards on a Sana Endpoint

Generate 10 Christmas card illustrations with a Sana text-to-image model on a
Nebius Endpoint, measure startup / load / generation times, and estimate cost
per asset. Then add a greeting caption locally.

| File | What it does |
| --- | --- |
| [christmas_cards.py](./christmas_cards.py) | Waits for the Endpoint, generates 10 cards, writes timings + cost to `metrics.json` |
| [add_greeting.py](./add_greeting.py) | Draws a text banner on each card (runs locally, no GPU cost) |

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python and dependencies from `pyproject.toml`)
- A running Sana Endpoint on Nebius (preemptible L40S) with its URL and token

## Setup

From the project root:

```bash
cp .env.example .env   # then fill in the values below
uv sync
```

`.env` keys used by this week:

| Key | Required | Description |
| --- | --- | --- |
| `SANA_URL` | yes | Endpoint base URL, including `http://` |
| `SANA_TOKEN` | yes | Endpoint bearer token. **Never commit or share it.** |
| `PRICE_PER_HOUR` | no* | USD/hour paid for the instance |
| `CREATED_AT` | no* | Console time you clicked Create (`HH:MM:SS`) |
| `RUNNING_AT` | no* | Console time status became RUNNING (`HH:MM:SS`) |

\* If not set, the script prompts for them at the end of the run.

## Run

1. Create the Endpoint in the Nebius console and note the **Created** time.
2. Note the time the status turns **RUNNING**.
3. Generate the cards:

   ```bash
   uv run wk1/christmas_cards.py
   ```

   The script polls `/v1/models` until the model is ready (gives up after
   30 min), then generates 10 images at 1024×1024.
4. **Stop or delete the Endpoint** in the console as soon as it prints
   "All 10 saved" — it bills until you do.
5. Add a greeting (optional custom text):

   ```bash
   uv run wk1/add_greeting.py
   uv run wk1/add_greeting.py "Merry Chrismas"
   ```

   By default the output is a 768px JPG (quality 80, ~150 KB/card instead of
   ~2 MB PNG). Override with:

   | Option | Default | Effect |
   | --- | --- | --- |
   | `--format png\|jpg\|webp` | `jpg` | `png` is lossless but ~10× larger |
   | `--quality 1-100` | `80` | jpg/webp quality (lower = smaller) |
   | `--max-size PX` | `768` | downscale so the longest side ≤ PX; `0` keeps original size |

   ```bash
   uv run wk1/add_greeting.py --format png --max-size 0   # full-size lossless (~2 MB/card)
   ```

## Output

```
runs/christmas/
├── card-01.png … card-10.png   # raw generations
├── metrics.json                # timings and cost
└── final/card-*.{png,jpg,webp} # cards with greeting banner
```

`runs/` is Git-ignored.

## Cost model

With `p = PRICE_PER_HOUR / 3600` (USD per second):

- **Fixed cost per run** `F = (startup_s + model_load_s) × p`
  - `startup_s` = RUNNING − Created (from the console)
  - `model_load_s` = model ready − RUNNING
- **Per-asset cost** `c = median_generation_s × p`
- **Projected cost per asset** for a batch of N = 1000: `F / N + c`

All values are written to `runs/christmas/metrics.json`.
