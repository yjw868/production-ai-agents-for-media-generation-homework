"""A free rehearsal: the real tools, limits, saved state and resume logic, with fake GPUs and LLMs.

One child gets a fix, one never passes, and the cartoon Job is stopped partway through.
"""

import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from . import agent, gpu, settings
from .report import report
from .review import Review
from .story import Child, Plan, Run, Story
from .worker import make_cartoons as worker

STOP_AFTER = 4  # clips made before the first cartoon Job is "interrupted"


class FakeCloud:
    """Jobs finish at once, the bucket is a folder, and the editor returns plain pictures."""

    def __init__(self, folder: Path):
        self.bucket = folder / "bucket"
        self.bucket.mkdir()
        self.states: dict[str, str] = {}
        self.deleted: list[str] = []

    def s3(self, _sync, source, target, *_):
        local = lambda p: self.bucket / p.split("/", 3)[3] if p.startswith("s3://") else Path(p)  # noqa: E731
        if local(source).exists():
            shutil.copytree(local(source), local(target), dirs_exist_ok=True)

    def nebius(self, _ai, kind, action, *rest):
        if kind == "endpoint":
            self.deleted.append(rest[1])
            return {}
        return {"status": {"state": self.states[rest[0]]}}

    def job(self, **spec):
        request = json.loads(Path(spec["inject_files"][1].rsplit(":", 1)[0]).read_text())
        out = self.bucket / request["out"].removeprefix("/data/")
        job_id = f"job-{len(self.states) + 1}"

        def create():
            run = self.draw if "draw_scenes" in spec["command"][1] else self.animate
            self.states[job_id] = run(out, request)
            return SimpleNamespace(id=job_id)

        return SimpleNamespace(create=create)

    def draw(self, out, request):
        for item in request["items"]:
            path = out / item["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            worker.make(path, request["job"], lambda p: Image.new("RGB", (832, 480), "navy").save(p))
        return "COMPLETED"

    def animate(self, out, request):
        made = 0
        for item in request["items"]:
            for name in ("greeting.wav", "clip-1.mp4", "clip-2.mp4", "clip-3.mp4", "cartoon.mp4"):
                path = out / item["id"] / name
                if name.startswith("clip") and not worker.done(path):
                    if made == STOP_AFTER and request["job"].endswith("-1"):
                        return "CANCELLED"
                    made += 1
                worker.make(path, request["job"], lambda p: p.write_bytes(b"fake"))
        return "COMPLETED"


class FakeEditor:
    def __init__(self, run):
        gpu.check_budget(run, gpu.EDITOR_MINUTES)
        record = {"kind": "editor", "id": "editor-1", "name": "e", "created": gpu.now(), "finished": None}
        gpu.save_uses(run, [*gpu.gpu_uses(run), record])

    def edit(self, images, prompt, seed):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            Image.new("RGB", (832, 480), "darkgreen").save(f.name)
            return Path(f.name).read_bytes()


def fake_judge():
    """a passes, b passes after one fix, c never passes."""
    calls: dict[str, int] = {}

    def reply(messages, info):
        text = str(messages[0].parts[0].content[0])
        who = next(i for i in "abc" if f"look-{i}" in text)
        calls[who] = calls.get(who, 0) + 1
        ok = who == "a" or (who == "b" and calls[who] == 2)
        review = (
            {"verdict": "PASS"}
            if ok
            else {"verdict": "RETRY", "scene_to_fix": 3, "problems": ["wrong toy"], "fix": "show the kite"}
        )
        return ModelResponse([ToolCallPart(info.output_tools[0].name, review)])

    return Agent(FunctionModel(reply), output_type=Review)


def scripted_studio(run: Run) -> FunctionModel:
    """Stands in for the LLM: chooses the next tool from the state of the run."""

    def reply(messages, info):
        ids = lambda status: [i for i, s in run.stories.items() if s.status == status]  # noqa: E731
        jobs = [u for u in gpu.gpu_uses(run) if u["kind"] == "pictures"]
        cartoons = [u for u in gpu.gpu_uses(run) if u["kind"] == "cartoons"]
        if not jobs:
            call = ("draw_opening_scenes", {})
        elif any(1 not in s.pictures for s in run.stories.values()):
            call = ("job_status", {"job_id": jobs[-1]["id"]})
        elif ids("planned") and run.editor is None:
            call = ("start_editor", {})
        elif ids("planned"):
            call = ("draw_gift_and_play", {"child_ids": ids("planned")})
        elif ids("drawn"):
            call = ("review_stories", {"child_ids": ids("drawn")})
        elif ids("retry"):
            call = ("fix_stories", {"child_ids": ids("retry")})
        elif run.editor is not None:
            call = ("stop_editor", {})
        elif not cartoons:
            call = ("make_cartoons", {})
        else:
            return ModelResponse([TextPart("Done.")])
        return ModelResponse([ToolCallPart(*call)])

    return FunctionModel(reply)


async def rehearse() -> dict:
    """Run it all in a temporary folder, check every promise, and return the report."""
    with tempfile.TemporaryDirectory() as folder:
        cloud = FakeCloud(Path(folder))
        with (
            patch.object(settings, "RUNS", Path(folder) / "runs"),
            patch.dict("os.environ", BUCKET="fake"),
            patch.object(gpu, "s3", cloud.s3),
            patch.object(gpu, "nebius", cloud.nebius),
            patch.object(gpu.ns, "Job", cloud.job),
            patch.object(agent, "Editor", FakeEditor),
            patch.object(agent, "make_judge", lambda judge=fake_judge(): judge),
        ):
            run = Run("rehearsal", spend=True)
            plan = Plan(toy="kite", wish="w", gift="g", play="p", motions=["m"] * 3, greeting="hello")
            for i in "abc":
                child = Child(id=i, name=i.upper(), age=7, wishlist="kite", look=f"look-{i}")
                run.save(Story(child=child, plan=plan))

            await agent.run_studio(run, scripted_studio(run))
            assert {i: s.status for i, s in run.stories.items()} == {
                "a": "passed", "b": "passed", "c": "needs_person"
            }
            assert run.stories["c"].fixes == settings.MAX_FIXES, "the fix limit was not kept"
            assert cloud.deleted == ["editor-1"], "the editor was not deleted exactly once"

            first = gpu.gpu_uses(run)[-1]["id"]
            assert gpu.job_state(run, first) == "CANCELLED"
            before = gpu.finished_files(run)
            assert sum("clip" in f for f in before) == STOP_AFTER

            run = Run("rehearsal", spend=True)  # as after a kernel restart
            second = agent.start_cartoons(run)
            assert second != first and gpu.wait_for_job(run, second) == "COMPLETED"
            after = gpu.finished_files(run)
            redone = [f for f in before if after[f] != before[f]]
            assert not redone, f"made again after the resume: {redone}"
            assert sum("clip" in f for f in after) == 6, "a rejected story was animated"

            uses = len(gpu.gpu_uses(run))  # running the notebook again must not rent anything
            assert "already finished" in await agent.run_studio(run, scripted_studio(run))
            assert agent.start_cartoons(run) == second and len(gpu.gpu_uses(run)) == uses

            result = report(run)
            assert result["accepted"] == 2 and not result["slo"]["success"]
            assert "wrong toy" in (run.folder / "review.csv").read_text()

            run.spend = False
            try:
                gpu.check_budget(run, 1)
            except RuntimeError:
                pass
            else:
                raise AssertionError("a GPU could start with SPEND = False")
            return result
