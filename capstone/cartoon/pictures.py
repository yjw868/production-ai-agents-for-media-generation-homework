"""Scenes 2 and 3, and fixes: every one edits earlier pictures, so the child stays the same."""

import base64
import html
import json
import time
from pathlib import Path

from . import settings as cfg
from .gpu import now
from .story import SCENES, Run, picture_prompt


def file_name(scene: int, attempt: int) -> str:
    return f"scene-{scene}-v{attempt}.png"  # versions are kept, as evidence of what was fixed


def draw(run: Run, child_id: str, first_scene: int, fix: str = "") -> None:
    """Draw first_scene and every later scene. fix is the judge's advice for first_scene."""
    story = run.stories[child_id]
    folder = run.files / child_id
    folder.mkdir(exist_ok=True)
    version = story.fixes + 1
    for scene in SCENES[first_scene - 1 :]:
        path = folder / file_name(scene, version)
        prompt = picture_prompt(story, scene)
        if scene == 1:  # a fix: edit the opening picture itself
            prompt = f"Correct this picture and change nothing else. {prompt}"
            sources = [run.picture(child_id, 1)]
        else:
            sources = [run.picture(child_id, s) for s in range(1, scene)]
        if fix and scene == first_scene:
            prompt += f" Important: {fix}"
        if not path.with_name(path.name + ".json").exists():  # skip what a stopped run finished
            start = time.monotonic()
            path.write_bytes(run.editor.edit(sources, prompt, cfg.SEED + story.fixes))
            record = {"seconds": round(time.monotonic() - start, 2), "made_at": now(), "prompt": prompt}
            path.with_name(path.name + ".json").write_text(json.dumps(record))
        story.pictures[scene] = path.name
        run.save(story)
    story.status = "drawn"
    run.save(story)


def show_story(paths: list[Path], caption: str = "", width: int = 300):
    """Pictures side by side in a notebook."""
    from IPython.display import HTML

    images = "".join(
        f'<img style="width:{width}px;margin:3px" src="data:image/png;base64,'
        f'{base64.b64encode(Path(p).read_bytes()).decode()}">'
        for p in paths
    )
    return HTML(f"<div>{images}<br>{html.escape(caption)}</div>")
