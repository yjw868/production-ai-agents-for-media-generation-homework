"""Runs inside a GPU Job, on the course worker image: draws scene 1 for every child with Sana."""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")  # the course worker's own code

TRIM = 64  # drawn taller, then cut from the bottom, where Sana likes to paint a signature


def main(request_path: str) -> None:
    import torch
    from common import load_pipeline
    from models import SANA

    request = json.loads(Path(request_path).read_text())
    out = Path(request["out"])
    width, height = request["width"], request["height"]
    todo = [i for i in request["items"] if not (out / (i["file"] + ".json")).exists()]
    print(f"{len(todo)} of {len(request['items'])} pictures to draw", flush=True)
    if not todo:
        return
    spec = SANA.with_overrides(width=width, height=height + TRIM)
    pipe = load_pipeline(spec)
    for item in todo:
        start = time.monotonic()
        generator = torch.Generator(device="cuda").manual_seed(item["seed"])
        image = pipe(prompt=item["prompt"], **spec.params, generator=generator).images[0]
        path = out / item["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        image.crop((0, 0, width, height)).save(path)
        record = {
            "seconds": round(time.monotonic() - start, 2),
            "made_at": datetime.now(timezone.utc).isoformat(),
            "job": request["job"],
        }
        Path(f"{path}.json").write_text(json.dumps(record))  # written last: the file is complete
        print(f"{item['file']} {record['seconds']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
