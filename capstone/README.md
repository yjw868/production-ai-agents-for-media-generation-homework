# The Christmas Wish Cartoon

**Track:** Standard. An agent turns a toy shop's mailing list into short personalised cartoons, in which the same child makes a wish, receives the toy and plays with it. The full plan is in [PROPOSAL.md](PROPOSAL.md).

All children, looks and the shop, Tinselwick Toys, are invented.

## Files

| File | What it is |
|---|---|
| `01_test_functions.ipynb` | Try each function. Free until you turn a switch on |
| `02_final_project.ipynb` | The full run: 10 children |
| `cartoon/settings.py` | Shop name, style, voice, models, prices, limits |
| `cartoon/story.py` | Children, the planner, prompts, saved state |
| `cartoon/gpu.py` | Jobs, the picture-editing Endpoint, storage, cost |
| `cartoon/pictures.py`, `review.py` | Scenes 2 and 3, and the judge |
| `cartoon/agent.py` | The agent and its tools |
| `cartoon/report.py` | Success, time and cost against the targets |
| `cartoon/rehearsal.py` | A free run with fake GPUs, used by the test notebook |
| `cartoon/worker/` | Scripts that run inside the GPU Jobs |
| `data/` | 10 children for the final run and 12 for practice |

## Set up

1. From the repository root: `uv sync`
2. Copy `.env.example` to `.env` in this folder and fill it in. Never commit `.env`.
3. Sign in to the Nebius CLI, and set up the AWS CLI for your bucket (course lesson 1.4).
4. Put today's H100 Spot price in `cartoon/settings.py`.
5. Open `01_test_functions.ipynb` from this folder and run it.
