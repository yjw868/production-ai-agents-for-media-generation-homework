"""The studio agent: it decides what to do next; the tools enforce the limits."""

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import FunctionToolCallEvent
from pydantic_ai.usage import UsageLimits

from . import settings as cfg
from .gpu import (
    FINAL,
    Editor,
    delete_editors,
    download,
    finished_files,
    gpu_uses,
    submit,
    upload,
    wait_for_job,
)
from .pictures import draw, file_name
from .review import make_judge, review_story
from .story import SCENES, Run, Story, llm, picture_prompt

INSTRUCTIONS = """
You run a small cartoon studio. Each child's story needs three pictures that pass review.

1. Call draw_opening_scenes, then job_status until that Job is COMPLETED.
2. Call start_editor, then draw_gift_and_play for the children whose status is planned.
3. Call review_stories for every story that is drawn.
4. Call fix_stories for the stories with status retry, then review those again.
   Repeat until no story has status retry.
5. Call stop_editor as soon as nothing is left to fix: it costs money while it runs.
6. Call make_cartoons once, then stop. Don't wait for that Job.

If a Job fails, start it again once. Finish with how many stories passed, which need a person,
and the ID of the cartoon Job.
""".strip()


def children(run: Run, ids: list[str], *statuses: str) -> list[Story]:
    """The stories for these ids, refusing unknown ids and wrong states."""
    if not ids:
        raise ModelRetry("Send at least one child id.")
    for child_id in ids:
        if child_id not in run.stories:
            raise ModelRetry(f"Unknown id {child_id}. Known: {', '.join(run.stories)}")
        if run.stories[child_id].status not in statuses:
            raise ModelRetry(
                f"{child_id} is {run.stories[child_id].status}; this tool needs {' or '.join(statuses)}."
            )
    return [run.stories[i] for i in dict.fromkeys(ids)]


def need_editor(run: Run) -> None:
    if run.editor is None:
        raise ModelRetry("The editor isn't running. Call start_editor first.")


def summary(run: Run) -> str:
    return "\n".join(f"{i}: {s.status}" for i, s in run.stories.items())


def draw_opening_scenes(ctx: RunContext[Run]) -> str:
    """Start the GPU Job that draws scene 1 for every child. Returns the Job ID at once."""
    run = ctx.deps
    items = [
        {"file": f"{i}/{file_name(1, 1)}", "prompt": picture_prompt(s, 1), "seed": cfg.SEED + n}
        for n, (i, s) in enumerate(run.stories.items())
        if 1 not in s.pictures
    ]
    if not items:
        return "Every child already has scene 1. Go on with start_editor."
    return submit(run, "pictures", {"items": items, "width": cfg.WIDTH, "height": cfg.HEIGHT})


def job_status(ctx: RunContext[Run], job_id: str) -> str:
    """A Job's state. Waits up to 3 minutes for it to end; call again if it is still running."""
    run = ctx.deps
    use = next((u for u in gpu_uses(run) if u["id"] == job_id and u["kind"] != "editor"), None)
    if use is None:
        raise ModelRetry("Unknown Job ID.")
    state = wait_for_job(run, job_id, max_s=180)
    if state in FINAL and use["kind"] == "pictures":
        collect_opening_scenes(run)
    return f"{state}\n{summary(run)}"


def collect_opening_scenes(run: Run) -> None:
    download(run)
    for child_id, story in run.stories.items():
        name = file_name(1, 1)
        if 1 not in story.pictures and (run.files / child_id / f"{name}.json").exists():
            story.pictures[1] = name
            run.save(story)


def start_editor(ctx: RunContext[Run]) -> str:
    """Start the picture editor and wait until it is ready. It takes several minutes."""
    if ctx.deps.editor is None:
        delete_editors(ctx.deps)  # one left over from a kernel restart would keep billing
        ctx.deps.editor = Editor(ctx.deps)
    return "The editor is ready."


def stop_editor(ctx: RunContext[Run]) -> str:
    """Delete the picture editor, so it stops costing money."""
    delete_editors(ctx.deps)
    return "The editor is gone."


def draw_gift_and_play(ctx: RunContext[Run], child_ids: list[str]) -> str:
    """Draw scenes 2 and 3 for these children, from their scene 1."""
    run = ctx.deps
    need_editor(run)
    stories = children(run, child_ids, "planned")
    if missing := [s.child.id for s in stories if 1 not in s.pictures]:
        raise ModelRetry(f"No scene 1 yet for {', '.join(missing)}.")
    for story in stories:
        draw(run, story.child.id, 2)
    return summary(run)


async def review_stories(ctx: RunContext[Run], child_ids: list[str]) -> str:
    """Have the judge check these children's three pictures. Returns verdicts and problems."""
    run = ctx.deps
    judge = make_judge()
    lines = []
    for story in children(run, child_ids, "drawn"):
        review = await review_story(run, judge, story.child.id)
        lines.append(f"{story.child.id}: {story.status}. {'; '.join(review.problems)}")
    return "\n".join(lines)


def fix_stories(ctx: RunContext[Run], child_ids: list[str]) -> str:
    """Redraw the scene the judge rejected, and the scenes after it, using the judge's fix."""
    run = ctx.deps
    need_editor(run)
    for story in children(run, child_ids, "retry"):
        fix_story(run, story)
    return summary(run)


def fix_story(run: Run, story: Story) -> None:
    review = story.reviews[-1]["review"]
    # Count the fix only when drawing starts from a reviewed version, so a restart doesn't count twice
    story.fixes = len(story.reviews)
    draw(run, story.child.id, review["scene_to_fix"], review["fix"])


def make_cartoons(ctx: RunContext[Run]) -> str:
    """Start the GPU Job that animates and voices every story that passed. Returns the Job ID."""
    run = ctx.deps
    if run.editor is not None:
        raise ModelRetry("Call stop_editor first.")
    if waiting := [i for i, s in run.stories.items() if s.status not in ("passed", "needs_person")]:
        raise ModelRetry(f"Not finished yet: {', '.join(waiting)}")
    return start_cartoons(run)


def cartoon_jobs(run: Run) -> list[str]:
    return [u["id"] for u in gpu_uses(run) if u["kind"] == "cartoons"]


def start_cartoons(run: Run) -> str:
    """Also used to resume: the worker skips every file that is already finished."""
    passed = [s for s in run.stories.values() if s.status == "passed"]  # no clip without a PASS
    if not passed:
        raise RuntimeError("No story passed, so there is nothing to animate.")
    jobs = cartoon_jobs(run)
    done = finished_files(run)
    if jobs and all(f"{s.child.id}/cartoon.mp4" in done for s in passed):
        return jobs[-1]  # everything is made: don't rent a GPU to find that out
    upload(run)
    items = [
        {
            "id": s.child.id,
            "name": s.child.name,
            "greeting": s.plan.greeting,
            "pictures": [s.pictures[n] for n in SCENES],
            "motions": s.plan.motions,
        }
        for s in passed
    ]
    return submit(run, "cartoons", {"items": items, "shop": cfg.SHOP_NAME, "voice": cfg.VOICE})


TOOLS = [
    draw_opening_scenes,
    job_status,
    start_editor,
    draw_gift_and_play,
    review_stories,
    fix_stories,
    stop_editor,
    make_cartoons,
]


async def print_tool_calls(ctx, events) -> None:
    async for event in events:
        if isinstance(event, FunctionToolCallEvent):
            print(f"{event.part.tool_name}({event.part.args})", flush=True)


async def run_studio(run: Run, model=None) -> str:
    """Let the agent work. Whatever happens, the editor is deleted at the end."""
    if jobs := cartoon_jobs(run):
        return f"The agent already finished this run. Cartoon Jobs: {', '.join(jobs)}"
    studio = Agent(
        model or llm(cfg.LLM),
        name="studio",
        deps_type=Run,
        tools=TOOLS,
        retries=3,
        instructions=INSTRUCTIONS,
        model_settings={"parallel_tool_calls": False},
    )
    try:
        result = await studio.run(
            f"The children:\n{summary(run)}",
            deps=run,
            usage_limits=UsageLimits(request_limit=60),
            event_stream_handler=None if model else print_tool_calls,  # test models can't stream
        )
        return result.output
    finally:
        delete_editors(run)
