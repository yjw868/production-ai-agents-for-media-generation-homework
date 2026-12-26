"""One child's story: the record, the plan the LLM writes, and the saved state."""

import csv
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from . import settings as cfg

SCENES = (1, 2, 3)


class Child(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9-]+$")  # used in file names
    name: str = Field(min_length=1)
    age: int = Field(ge=1, le=18)
    wishlist: str = Field(min_length=1)
    look: str = Field(min_length=1)


class Plan(BaseModel):
    toy: str = Field(description="One toy from the wishlist that a child can be shown using")
    wish: str = Field(description="Scene 1, e.g. 'standing on a snowy hill, looking up at the stars'")
    gift: str = Field(description="Scene 2, e.g. 'unwrapping a brass telescope beside a Christmas tree'")
    play: str = Field(description="Scene 3, e.g. 'looking at the stars through the brass telescope'")
    motions: list[str] = Field(
        min_length=3, max_length=3, description="One small, gentle movement per scene"
    )
    greeting: str = Field(description="About 30 spoken words, using the child's name and the toy")


class Story(BaseModel):
    child: Child
    plan: Plan
    pictures: dict[int, str] = {}  # scene -> file name of its current picture
    reviews: list[dict] = []
    fixes: int = 0
    status: str = "planned"  # planned, drawn, passed, retry, needs_person
    tokens_in: int = 0
    tokens_out: int = 0


def load_children(path: Path) -> list[Child]:
    with open(path, newline="", encoding="utf-8") as f:
        children = [Child.model_validate(row) for row in csv.DictReader(f)]
    if len({c.id for c in children}) != len(children):
        raise ValueError(f"{path} has a repeated id")
    return children


def llm(name: str) -> OpenAIChatModel:
    """A model on Nebius Token Factory."""
    return OpenAIChatModel(
        name,
        provider=OpenAIProvider(
            base_url="https://api.tokenfactory.nebius.com/v1/", api_key=os.environ["NEBIUS_API_KEY"]
        ),
    )


def plan_problem(child: Child, plan: Plan) -> str | None:
    """What is wrong with the plan, or None."""
    words = [w for w in plan.toy.lower().split() if len(w) > 2]
    if not any(w in child.wishlist.lower() for w in words):
        return f"The toy must come from the wishlist: {child.wishlist}"
    if child.name.lower() not in plan.greeting.lower():
        return f"The greeting must say the name {child.name}"
    if not 15 <= len(plan.greeting.split()) <= 40:
        return "The greeting must have 15 to 40 words, so it fits the video"
    return None


def make_planner(model=None) -> Agent:
    planner = Agent(
        model or llm(cfg.LLM),
        name="planner",
        deps_type=Child,
        output_type=Plan,
        retries=3,
        instructions=(
            "Plan a three-scene Christmas cartoon for one child: making a wish, receiving the toy, "
            "using the toy. Pick one toy. Describe each scene as a short phrase about what the child "
            "is doing and where. Only this one child appears. Don't describe the child's looks or "
            "gender, and don't put writing in the scenes. The greeting is warm and simple, like: "
            "'Merry Christmas, Emma! You wished for a telescope, and here it is. "
            "May every night be full of stars.'"
        ),
    )

    @planner.output_validator
    def check(ctx: RunContext[Child], plan: Plan) -> Plan:
        if problem := plan_problem(ctx.deps, plan):
            raise ModelRetry(problem)
        return plan

    return planner


async def plan_story(planner: Agent, child: Child) -> Story:
    result = await planner.run(f"Age: {child.age}\nName: {child.name}\nWishlist: {child.wishlist}", deps=child)
    usage = result.usage
    return Story(
        child=child, plan=result.output, tokens_in=usage.input_tokens, tokens_out=usage.output_tokens
    )


def picture_prompt(story: Story, scene: int) -> str:
    """The prompt for one scene. Scene 1 is drawn from text; 2 and 3 edit earlier pictures."""
    child, plan = story.child, story.plan
    rules = "Only one child. No text, no letters, no signature, no logo."
    keep = f"Keep the child's face, hair and clothes unchanged: {child.look}."
    if scene == 1:
        return (
            f"{cfg.STYLE}. A {child.age}-year-old child with {child.look}, {plan.wish}. "
            f"The whole child is visible in the middle of a wide picture. {rules}"
        )
    if scene == 2:
        return f"Show the same child {plan.gift}. {keep} Same style: {cfg.STYLE}. {rules}"
    return (
        f"Show the child from image 1 with the {plan.toy} from image 2: {plan.play}. "
        f"{keep} The {plan.toy} looks the same as in image 2. Same style: {cfg.STYLE}. {rules}"
    )


class Run:
    """One run's folder: stories/<id>.json, jobs.json, and files/, a copy of the bucket folder."""

    def __init__(self, run_id: str, *, spend: bool = False):
        if not run_id.replace("-", "").isalnum() or run_id != run_id.lower() or len(run_id) > 30:
            raise ValueError("Use up to 30 lowercase letters, digits or hyphens for the run name")
        self.run_id = run_id
        self.spend = spend  # False: anything that rents a GPU refuses to start
        self.folder = cfg.RUNS / run_id
        self.files = self.folder / "files"
        self.prefix = f"capstone/{run_id}"
        self.editor = None
        (self.folder / "stories").mkdir(parents=True, exist_ok=True)
        self.files.mkdir(exist_ok=True)
        self.stories = {
            p.stem: Story.model_validate_json(p.read_text())
            for p in sorted((self.folder / "stories").glob("*.json"))
        }

    def save(self, story: Story) -> None:
        self.stories[story.child.id] = story
        write(self.folder / "stories" / f"{story.child.id}.json", story.model_dump_json(indent=2))

    def picture(self, child_id: str, scene: int) -> Path:
        return self.files / child_id / self.stories[child_id].pictures[scene]


def write(path: Path, text: str) -> None:
    """Replace a file only once the new contents are complete."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default
