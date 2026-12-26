"""The judge: looks at a child's three pictures together."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator
from pydantic_ai import Agent, BinaryContent

from . import settings as cfg
from .story import SCENES, Run, Story, llm

INSTRUCTIONS = """
You check three pictures of one cartoon, in order: scene 1, scene 2, scene 3.
PASS only if all of this is true:
- the same child is in all three: same hair, same clothes, same apparent age;
- the toy in the brief is clearly visible in scenes 2 and 3, and is the same toy;
- each scene shows what the brief says;
- no picture has other people, text, letters, a logo or a signature. Look in the corners.
Otherwise RETRY: name the first scene to redraw, list the problems and say how to fix that scene.
""".strip()


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    scene_to_fix: Literal[1, 2, 3] | None = None
    problems: list[str] = []
    fix: str = ""

    @model_validator(mode="after")
    def retry_is_complete(self):
        if self.verdict == "RETRY" and not (self.scene_to_fix and self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs scene_to_fix, at least one problem and a fix.")
        return self


def make_judge(model=None) -> Agent:
    return Agent(
        model or llm(cfg.JUDGE), name="judge", output_type=Review, retries=2, instructions=INSTRUCTIONS
    )


def brief(story: Story) -> str:
    plan = story.plan
    return (
        f"The child: about {story.child.age} years old, {story.child.look}.\nThe toy: {plan.toy}.\n"
        f"Scene 1: {plan.wish}\nScene 2: {plan.gift}\nScene 3: {plan.play}"
    )


async def judge_pictures(judge: Agent, text: str, pictures: list[Path]):
    """One judge call. Returns the run: .output is the Review."""
    content = [text]
    for scene, path in zip(SCENES, pictures, strict=True):
        content += [f"Scene {scene}:", BinaryContent(data=path.read_bytes(), media_type="image/png")]
    return await judge.run(content)


async def review_story(run: Run, judge: Agent, child_id: str) -> Review:
    """Judge a story once per version of its pictures, and save the verdict."""
    story = run.stories[child_id]
    pictures = dict(story.pictures)
    for old in story.reviews:  # asking again is no second vote
        if old["pictures"] == list(pictures.values()):
            return Review.model_validate(old["review"])
    result = await judge_pictures(judge, brief(story), [run.picture(child_id, s) for s in SCENES])
    review = result.output
    story.reviews.append({"pictures": list(pictures.values()), "review": review.model_dump()})
    story.tokens_in += result.usage.input_tokens
    story.tokens_out += result.usage.output_tokens
    if review.verdict == "PASS":
        story.status = "passed"
    else:
        story.status = "retry" if story.fixes < cfg.MAX_FIXES else "needs_person"
    run.save(story)
    return review
