"""Pick the children for the project from the course's synthetic list. Run once:

    uv run capstone/data/make_children.py wk3/orders_raw.csv

children.csv: 10 for the final run, 3 of them with several wishes.
practice.csv: 12 others, for rehearsals and for testing the judge.
"""

import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
SEED = 42
NOT_TOYS = {"patterns", "filament", "reading lamp", "crafts, filament", "camping gear"}
# Invented looks, given out in order: never guessed from a child's name.
LOOKS = [
    "curly red hair, a yellow winter coat and a blue scarf",
    "short black hair, a red winter coat and a white scarf",
    "long brown braids, a green winter coat and an orange scarf",
    "straight blond hair, a purple winter coat and a yellow scarf",
    "short curly black hair, an orange winter coat and a teal scarf",
    "wavy dark brown hair, a sky-blue winter coat and a red scarf",
    "a black bob haircut, a pink winter coat and a green scarf",
    "messy light brown hair, a navy winter coat and a mustard scarf",
    "black hair in two puffs, a white winter coat and a purple scarf",
    "short ginger hair, a forest-green winter coat and a cream scarf",
]


def main(source: str) -> None:
    with open(source, newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f)
            if 4 <= int(r["age"]) <= 10 and r["wishlist"].lower() not in NOT_TOYS
        ]
    single = [r for r in rows if "," not in r["wishlist"]]
    several = [r for r in rows if "," in r["wishlist"]]
    rng = random.Random(SEED)
    final = rng.sample(single, 7) + rng.sample(several, 3)
    chosen = {r["id"] for r in final}
    practice = rng.sample([r for r in rows if r["id"] not in chosen], 12)
    for name, group in (("children.csv", final), ("practice.csv", practice)):
        with open(HERE / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["id", "name", "age", "wishlist", "look"])
            writer.writeheader()
            for i, row in enumerate(group):
                writer.writerow({**row, "look": LOOKS[i % len(LOOKS)]})


if __name__ == "__main__":
    main(sys.argv[1])
