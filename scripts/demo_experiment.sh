#!/usr/bin/env bash
# The demo experiment: ACT on ALOHA transfer-cube through the full stress suite, a replanning
# variant on the same seeds, and Diffusion on PushT. Rows stream into runs/*/episodes.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
M=outputs/models
uv run relia run --policy $M/act_aloha_sim_transfer_cube_human --env aloha --task AlohaTransferCube-v0 \
  --name act --out runs/act --n 200 --n-stress 40
uv run relia run --policy $M/act_replan50 --env aloha --task AlohaTransferCube-v0 \
  --name act_replan50 --out runs/act_replan50 --n 200 --n-stress 40 \
  --axes object_shift,brightness,latency --severities 1.0
uv run relia run --policy $M/diffusion_pusht --env pusht --task PushT-v0 \
  --name diffusion_pusht --out runs/diffusion_pusht --n 50 --n-stress 20 \
  --axes brightness,noise,latency --severities 1.0
echo DONE
