"""Nebius: Jobs with saved IDs, the picture-editing Endpoint, the bucket, and what it all cost."""

import base64
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import nebius_serverless as ns
import requests

from . import settings as cfg
from .story import Run, read_json, write

FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED", "DELETED"}
# kind -> (worker script, time limit, minutes to assume when checking the budget)
JOBS = {
    "pictures": ("draw_scenes.py", "1h", 8),
    "cartoons": ("make_cartoons.py", "2h", 65),
}
EDITOR_MINUTES = 30


def nebius(*args: str) -> dict:
    result = subprocess.run(["nebius", *args, "--format", "json"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:  # --async commands can print a plain ID
        return {"output": result.stdout.strip()}


def s3(*args: str) -> str:
    endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")
    result = subprocess.run(
        ["aws", "s3", *args, "--endpoint-url", endpoint], capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(f"aws s3 {args[0]}: {result.stderr.strip()}")
    return result.stdout


def download(run: Run) -> None:
    s3("sync", f"s3://{os.environ['BUCKET']}/{run.prefix}/", str(run.files), "--only-show-errors")


def upload(run: Run) -> None:
    s3("sync", str(run.files), f"s3://{os.environ['BUCKET']}/{run.prefix}/", "--only-show-errors")


# --- Records and limits ---------------------------------------------------------------------


def now() -> str:
    return datetime.now(UTC).isoformat()


def gpu_uses(run: Run) -> list[dict]:
    """Every Job and Endpoint of this run: kind, id, created, finished."""
    return read_json(run.folder / "jobs.json", [])


def save_uses(run: Run, uses: list[dict]) -> None:
    write(run.folder / "jobs.json", json.dumps(uses, indent=2))


def gpu_usd(run: Run) -> float:
    """Estimated GPU cost, from creation to finish. Something still running counts until now."""
    seconds = sum(
        (
            datetime.fromisoformat(u["finished"] or now()) - datetime.fromisoformat(u["created"])
        ).total_seconds()
        for u in gpu_uses(run)
    )
    return seconds / 3600 * cfg.GPU_USD_PER_HOUR


def check_budget(run: Run, minutes: float) -> None:
    if not run.spend:
        raise RuntimeError("This rents a GPU. Set SPEND = True when you are ready to pay for it.")
    expected = gpu_usd(run) + minutes / 60 * cfg.GPU_USD_PER_HOUR
    if expected > cfg.BUDGET_USD:
        raise RuntimeError(f"Budget: this could bring the run to ${expected:.2f}, limit ${cfg.BUDGET_USD}")


# --- Jobs -----------------------------------------------------------------------------------


def job_state(run: Run, job_id: str) -> str:
    """The Job's state now. The finish time is saved the first time it has ended."""
    uses = gpu_uses(run)
    use = next(u for u in uses if u["id"] == job_id)
    if use["finished"]:
        return use["state"]
    status = nebius("ai", "job", "get", job_id)["status"]
    if status["state"] in FINAL:
        use.update(state=status["state"], finished=status.get("finished_at") or now())
        save_uses(run, uses)
    return status["state"]


def submit(run: Run, kind: str, request: dict) -> str:
    """Start a Job and return its ID at once. One that is still running is returned, not repeated."""
    script, timeout, minutes = JOBS[kind]
    earlier = [u for u in gpu_uses(run) if u["kind"] == kind]
    for use in earlier:
        if job_state(run, use["id"]) not in FINAL:
            return use["id"]
    check_budget(run, minutes)
    name = f"{run.run_id}-{kind}-{len(earlier) + 1}"
    request_file = run.folder / f"{name}.json"
    write(request_file, json.dumps({**request, "out": f"/data/{run.prefix}", "job": name}, indent=2))
    created = now()
    # ponytail: a crash between create() and save_uses() loses the ID; the time limit caps the cost.
    # Save an idempotency_key first if that ever happens.
    job = ns.Job(
        name=name,
        image=cfg.WORKER_IMAGE,
        command=["python", f"/job/{script}", "/job/request.json"],
        gpu="h100",
        pricing="spot",
        timeout=timeout,
        disk="500Gi",  # the models are 127 GB
        volumes=[f"s3://{os.environ['BUCKET']}:/data"],
        inject_files=[f"{cfg.WORKER / script}:/job/{script}", f"{request_file}:/job/request.json"],
    ).create()
    record = {"kind": kind, "id": job.id, "name": name, "created": created, "finished": None}
    save_uses(run, [*gpu_uses(run), record])
    return job.id


def wait_for_job(run: Run, job_id: str, *, max_s: float = 7800, every_s: float = 20) -> str:
    """Check until the Job has ended or max_s has passed, and return its state."""
    deadline = time.monotonic() + max_s
    while (state := job_state(run, job_id)) not in FINAL and time.monotonic() < deadline:
        time.sleep(every_s)
    return state


def cancel_job(run: Run, job_id: str) -> str:
    if job_state(run, job_id) not in FINAL:
        nebius("ai", "job", "cancel", job_id, "--async")
    return wait_for_job(run, job_id, max_s=600, every_s=5)


def finished_files(run: Run) -> dict[str, str]:
    """{file: when it was made}, from the small record saved next to each finished file."""
    download(run)
    records = {
        str(p.relative_to(run.files)).removesuffix(".json"): json.loads(p.read_text())
        for p in run.files.glob("*/*.json")
    }
    return {name: r["made_at"] for name, r in records.items()}


# --- The picture editor: an Endpoint that bills until it is deleted ---------------------------


class Editor:
    """Qwen-Image-Edit on an H100: earlier pictures and an instruction in, one new picture out."""

    def __init__(self, run: Run):
        check_budget(run, EDITOR_MINUTES)
        self.run = run
        name = f"{run.run_id}-editor-{datetime.now():%H%M%S}"
        created = now()
        self.endpoint = ns.Endpoint(
            name=name,
            image=cfg.EDITOR_IMAGE,
            command=["vllm", "serve", cfg.EDITOR_MODEL, "--omni", "--host", "0.0.0.0", "--port", "8000"],
            port=8000,
            gpu="h100",
            pricing="spot",
            disk="500Gi",
            shm="16Gi",
        ).create()
        self.id = self.endpoint.id
        record = {"kind": "editor", "id": self.id, "name": name, "created": created, "finished": None}
        save_uses(run, [*gpu_uses(run), record])
        try:
            self.endpoint.wait("30m", probe="/v1/models")
            if self.endpoint.status != "RUNNING":
                raise RuntimeError(f"The editor is {self.endpoint.status}: check its logs")
        except BaseException:
            self.delete()  # never leave it billing
            raise

    def edit(self, images: list[Path], prompt: str, seed: int) -> bytes:
        response = requests.post(
            f"{self.endpoint.url}/v1/images/edits",
            headers={"Authorization": f"Bearer {self.endpoint.token}"},
            data={
                "model": cfg.EDITOR_MODEL,
                "prompt": prompt,
                "size": f"{cfg.WIDTH}x{cfg.HEIGHT}",
                "output_format": "png",
                "num_inference_steps": "20",
                "seed": str(seed),
            },
            files=[("image", (p.name, p.read_bytes(), "image/png")) for p in images],
            timeout=600,
        )
        response.raise_for_status()
        return base64.b64decode(response.json()["data"][0]["b64_json"])

    def delete(self) -> None:
        delete_editors(self.run)


def delete_editors(run: Run) -> None:
    """Delete every editor this run started, also after a kernel restart."""
    uses = gpu_uses(run)
    for use in uses:
        if use["kind"] == "editor" and not use["finished"]:
            try:
                nebius("ai", "endpoint", "delete", "--id", use["id"], "--async")
            except RuntimeError as error:
                if "notfound" not in str(error).lower().replace(" ", ""):
                    raise RuntimeError(f"{use['id']} may still be billing. Delete it in the console.") from error
            use.update(state="DELETED", finished=now())
            save_uses(run, uses)
    run.editor = None
