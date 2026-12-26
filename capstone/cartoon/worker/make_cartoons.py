"""Runs inside a GPU Job, on the course worker image: voice, clips and the finished cartoon.

Every finished file gets a small .json record, written last. A new Job with the same request
skips every file that has one, so an interrupted run continues where it stopped.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/app")  # the course worker's own code

SIZE = (832, 480)
FPS = 16
END_S = 3.0
MUSIC_VOLUME = 0.2  # the jingle sits under the voice


def done(path: Path) -> bool:
    return Path(f"{path}.json").exists()


def make(path: Path, job: str, build) -> None:
    """Build a file on local disk, copy it to the bucket once, then write its record."""
    if done(path):
        print(f"skip {path.parent.name}/{path.name}", flush=True)
        return
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / path.name
        build(local)
        shutil.copyfile(local, path)
    record = {
        "seconds": round(time.monotonic() - start, 2),
        "made_at": datetime.now(timezone.utc).isoformat(),
        "job": job,
    }
    Path(f"{path}.json").write_text(json.dumps(record))
    print(f"made {path.parent.name}/{path.name} {record['seconds']} s", flush=True)


def end_card(name: str, shop: str, fonts: Path, out: Path) -> None:
    image = Image.new("RGB", SIZE, "#7a1f2b")
    pen = ImageDraw.Draw(image)
    size = 64
    title = f"Merry Christmas, {name}!"
    while pen.textlength(title, ImageFont.truetype(str(fonts / "Inter-Bold.ttf"), size)) > 760:
        size -= 4  # long names
    for text, y, font, points in (
        (title, 190, "Inter-Bold.ttf", size),
        (f"With love from {shop}", 280, "Inter-Regular.ttf", 34),
        ("Made with AI", 440, "Inter-Regular.ttf", 22),
    ):
        face = ImageFont.truetype(str(fonts / font), points)
        pen.text((SIZE[0] / 2, y), text, font=face, fill="#fff4dc", anchor="mm")
    image.save(out)


def voice_seconds(path: Path) -> float:
    with wave.open(str(path)) as f:
        return f.getnframes() / f.getframerate()


def assemble(
    ffmpeg: str, clips: list[Path], clip_s: float, card: Path, voice: Path, jingle: Path, out: Path
) -> None:
    """Three clips, then the end card, with the voice over a quiet jingle."""
    scenes_s = clip_s * len(clips)
    end_s = max(END_S, voice_seconds(voice) + 0.5 - scenes_s)  # never cut the greeting off
    n = len(clips)
    parts = [f"[{i}:v]fps={FPS},scale={SIZE[0]}:{SIZE[1]},setsar=1,format=yuv420p[v{i}]" for i in range(n + 1)]
    parts.append("".join(f"[v{i}]" for i in range(n + 1)) + f"concat=n={n + 1}:v=1:a=0[v]")
    parts.append(
        f"[{n + 2}:a]volume={MUSIC_VOLUME}[m];"
        f"[{n + 1}:a][m]amix=inputs=2:duration=longest:normalize=0[a]"
    )
    command = [ffmpeg, "-y", "-loglevel", "error"]
    for clip in clips:
        command += ["-i", str(clip)]
    command += ["-loop", "1", "-framerate", str(FPS), "-t", f"{end_s:.2f}", "-i", str(card)]
    command += ["-i", str(voice), "-stream_loop", "-1", "-i", str(jingle)]
    command += ["-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]"]
    command += ["-t", f"{scenes_s + end_s:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    command += ["-metadata", "comment=AI-generated", str(out)]
    subprocess.run(command, check=True)


def main(request_path: str) -> None:
    import imageio_ffmpeg
    import torch
    from batch_inference import DEFAULT_TRACK, FONTS, free_gpu, load_video_model, load_voice
    from diffusers.utils import export_to_video
    from models import KOKORO, WAN_I2V

    import numpy as np

    request = json.loads(Path(request_path).read_text())
    out, job, items = Path(request["out"]), request["job"], request["items"]

    if any(not done(out / i["id"] / "greeting.wav") for i in items):
        speaker = load_voice()

        def speak(text: str, path: Path) -> None:
            audio = np.concatenate([np.asarray(c) for _, _, c in speaker(text, voice=request["voice"])])
            with wave.open(str(path), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(KOKORO.sample_rate)
                f.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())

        for item in items:
            make(out / item["id"] / "greeting.wav", job, lambda p: speak(item["greeting"], p))
        del speaker
        free_gpu()

    pipe = None
    for item in items:
        folder = out / item["id"]
        clips = [folder / f"clip-{n}.mp4" for n in (1, 2, 3)]
        for clip, picture, motion in zip(clips, item["pictures"], item["motions"]):
            if pipe is None and not done(clip):
                pipe = load_video_model()

            def animate(path: Path) -> None:
                prompt = (
                    f"{motion}. Gentle storybook motion, slow camera. The child's face, hair and "
                    "clothes stay the same. No new people, no text."
                )
                frames = pipe(
                    image=Image.open(folder / picture).convert("RGB"),
                    prompt=prompt,
                    **WAN_I2V.params,
                    generator=torch.Generator(device="cuda").manual_seed(WAN_I2V.seed),
                ).frames[0]
                export_to_video(frames, str(path), fps=FPS)

            make(clip, job, animate)

        make(folder / "end-card.png", job, lambda p: end_card(item["name"], request["shop"], FONTS, p))
        make(
            folder / "cartoon.mp4",
            job,
            lambda p: assemble(
                imageio_ffmpeg.get_ffmpeg_exe(), clips, WAN_I2V.num_frames / FPS,
                folder / "end-card.png", folder / "greeting.wav", DEFAULT_TRACK, p,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
