"""Success, time and cost for a run, checked against the SLO."""

import csv
import json
import math

from . import settings as cfg
from .gpu import gpu_usd
from .story import Run, write


def p95(values: list[float]) -> float | None:
    """Nearest rank. With 10 children this is the slowest one."""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def report(run: Run) -> dict:
    """Uses the local files: call gpu.download(run) first. Writes summary.json and review.csv."""
    rows = []
    for child_id, story in run.stories.items():
        records = [json.loads(p.read_text()) for p in (run.files / child_id).glob("*.json")]
        rows.append(
            {
                "id": child_id,
                "status": story.status,
                "passed_first_time": story.status == "passed" and story.fixes == 0,
                "has_video": (run.files / child_id / "cartoon.mp4.json").exists(),
                "gpu_seconds": round(sum(r["seconds"] for r in records), 1),
                "llm_usd": (
                    story.tokens_in * cfg.LLM_USD_PER_M[0] + story.tokens_out * cfg.LLM_USD_PER_M[1]
                )
                / 1e6,
            }
        )
    done = [r for r in rows if r["status"] == "passed" and r["has_video"]]
    # Planner and judge tokens; the studio agent's own tokens are not counted.
    usd = gpu_usd(run) + sum(r["llm_usd"] for r in rows)
    result = {
        "run_id": run.run_id,
        "children": len(rows),
        "accepted": len(done),
        "success_rate": len(done) / len(rows) if rows else 0.0,
        "first_attempt_pass_rate": sum(r["passed_first_time"] for r in rows) / len(rows) if rows else 0.0,
        "p95_gpu_seconds": p95([r["gpu_seconds"] for r in done]),
        "total_usd": round(usd, 4),
        "usd_per_accepted": round(usd / len(done), 4) if done else None,
        "rows": rows,
    }
    result["slo"] = {  # a number that can't be computed fails
        "success": result["success_rate"] >= cfg.SLO_MIN_SUCCESS,
        "p95": bool(done) and result["p95_gpu_seconds"] <= cfg.SLO_MAX_P95_S,
        "cost": bool(done) and result["usd_per_accepted"] <= cfg.SLO_MAX_USD,
    }
    write(run.folder / "summary.json", json.dumps(result, indent=2))
    with open(run.folder / "review.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "name", "problems"])
        for child_id, story in run.stories.items():
            if story.status == "needs_person":
                problems = story.reviews[-1]["review"]["problems"]
                writer.writerow([child_id, story.child.name, "; ".join(problems)])
    return result
