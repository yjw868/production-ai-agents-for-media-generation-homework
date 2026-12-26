"""Every choice in one place. Secrets come from capstone/.env."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parent / "worker"
RUNS = ROOT / "runs"
load_dotenv(ROOT / ".env", override=True)
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

# Creative choices
SHOP_NAME = "Tinselwick Toys"
STYLE = "cozy watercolor storybook illustration, warm golden light, soft snow"
VOICE = "af_bella"

# Models
LLM = "zai-org/GLM-5.3-Flash"  # planner and agent, on Token Factory
JUDGE = "zai-org/GLM-5.3-Flash"  # reads images; settle this after labelling practice stories
EDITOR_MODEL = "Qwen/Qwen-Image-Edit-2511"
EDITOR_IMAGE = "vllm/vllm-omni:v0.24.0"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"  # Sana, Kokoro, Wan2.2 and ffmpeg

# Pictures have the clip's shape, so nothing is cropped later
WIDTH, HEIGHT = 832, 480
SEED = 7

# Limits, enforced by code
MAX_FIXES = 2
BUDGET_USD = 10.0  # per run
GPU_USD_PER_HOUR = 0.85  # UPDATE to today's H100 Spot price before a paid run
LLM_USD_PER_M = (0.10, 0.30)  # input, output: UPDATE from the Token Factory price list

# SLO targets
SLO_MIN_SUCCESS = 0.8
SLO_MAX_P95_S = 360
SLO_MAX_USD = 1.00
