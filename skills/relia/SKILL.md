---
name: relia
description: Evaluate, compare and gate LeRobot / SO-101 robot policies and audit their datasets with relia. Use before training on a dataset, before an eval or a real-arm session, when comparing two checkpoints, or when gating a checkpoint in CI. Reports every rate as k/n with a 95% interval.
---

# relia for coding agents

relia measures robot policies the way a careful reviewer would: every success rate is k/n with
a 95% interval, two policies are compared on the same seeds (paired), and a race stops as soon
as the difference is clear. Install it with `uv tool install relia-robotics` (Python 3.12+;
`uv tool install "relia-robotics[camera]"` adds OpenCV for live camera checks, `[sim]` the
simulators) and run `relia <command>`, or `uv run relia <command>` from a checkout.

This file can be newer than the installed relia. If a flag below fails with `unrecognized
arguments`, run `uv tool upgrade relia-robotics`; if it still fails, the flag isn't released yet:
say so and leave that check out, or run the newest code with
`uvx --from "relia-robotics[camera] @ git+https://github.com/stock-code/relia" relia <command>`
(instead of `[camera]`: `[server]` for `ws://` and `zmq://` servers, `[sim]` for `check-view`,
with Python 3.12 or 3.13; add `--with pyarrow` for `--videos-only` on a v3.0 dataset).

## Which command, when

| Moment | Command | Exit codes |
|---|---|---|
| Before training on a dataset | `relia check-demos <dataset> --camera all` (`--json` for data, `--markdown` for a card to paste in a PR or Hub card; one camera with `--camera <name>`) | 0 clean, 1 contradictory demos on any camera, most demos end mid-motion, a metadata trap, or videos that don't match their rows, 2 bad input |
| Comparing two datasets of one task | `relia check-demos <a> --compare <b> --json` | as above |
| A dataset's metadata, without lerobot (any Python 3.12+) | `relia check-demos <dataset> --stats-only --json`: near-zero std (lerobot #5289), features without stats (#5719), NaN/Inf/negative std/min above max, bad or flat q01/q99 quantiles, camera stds the file's own quantiles rule out (#3697: written by lerobot 0.4.0 to 0.5.1; matters with `--dataset.use_imagenet_stats=false`), integer or bool policy features (#5852: values near 1e8, or a crash), malformed feature names (#5551), stats of the wrong shape, single-frame episodes (#5333), missing or blank camera stats, a camera that recorded only black. The full check runs the same audit (`metadata_findings` in its JSON). Also reads an OpenPI `norm_stats.json` (file or folder) and an Isaac-GR00T dataset (`meta/stats.json` + `meta/modality.json`, local or on the Hub; findings named by slice, e.g. `action.gripper[5]`, plus slices outside the vector; a state that never moves is not a finding there, since GR00T masks it) and a LeRobot v2.1 dataset (its `meta/episodes_stats.jsonl`, combined; no quantiles, so no quantile checks); `format` in the JSON says which, ending in `-v2.1` when the episodes' stats were combined. A Hub id or a pasted `https://huggingface.co/datasets/<owner>/<name>` link (optional `/tree/<revision>`); other links exit 2 without a request. Several datasets at once (a training mixture, formats mixed): `relia check-demos <a> <b> ... --stats-only --json` gives `{"datasets": [...], "findings_total": N}` (`--markdown`: one table); needs `--stats-only`. In CI: `uses: stock-code/relia/actions/audit-datasets@main` with `datasets:` one per line (outputs `verdict` clean, findings or error, and `markdown`) | 0 clean, 1 a trap (any dataset), 2 bad input (any dataset) or the Hub unreachable |
| A local dataset's videos, without lerobot (LeRobot v2.1, which GR00T trains on, or v3.0) | `relia check-demos <folder> --videos-only --json`: each episode's video play time against its row count, per camera; more than 2 frames off is flagged. Finds the silent image shift of a v3.0 to v2.1 cut made with `ffmpeg -ss ... -c copy` (NVIDIA/Isaac-GR00T#828); not a shift that keeps the length. Needs `ffprobe` or OpenCV (`relia-robotics[camera]`), and pyarrow for v3.0. The full check includes it (`video_check` in its JSON) and says when it could not measure | 0 all match, 1 a video is too long, too short, missing or unreadable, 2 bad input or no tool to measure with |
| Before an eval with lerobot-eval | `relia check-eval "<lerobot-eval command>" --strict --json` (image size and camera checks for `libero`, `aloha`, `pusht`, `metaworld`, `robocasa`) (`--markdown` for a card to paste in a PR or issue). In CI: `uses: stock-code/relia/actions/check-eval@main` with `command:` one lerobot-eval command, optional `strict: false` to only report (outputs `verdict` pass, traps or error, and `markdown`) | 0 nothing found, 1 a known trap (only with `--strict`; notes, such as lerobot #5755 and #5549, never fail it), 2 bad input |
| Before a session with a remote policy server (OpenPI, Isaac-GR00T, or any HTTP JSON endpoint) | `relia check-server <url> --fps 30 --chunk-size 50 --obs obs.json --json` (or `--markdown` for a paste-ready card; the endpoint is shown without query or credentials): p50/p95/p99/max round trip against the chunk deadline (chunk_size / fps, or `--deadline-ms`; `--fps` without `--chunk-size` takes the horizon from the reply's `[H, D]` or `[1, H, D]` shape, recorded as `chunk_size_from: "server reply"`, which assumes the robot plays the whole chunk; a reply with no single horizon exits 2), NaN/Inf actions, an action shape that changes, the same actions for every input. `--concurrency N` (with `--stagger-ms`) then lets N clients ask at once, for several robots on one server: late or failed calls and replies that belong to another request (`concurrency` in the JSON). `ws://` speaks OpenPI's websocket + msgpack protocol (needs `relia-robotics[server]`); `zmq://host:port` speaks Isaac-GR00T's ZeroMQ + msgpack protocol (same extra; the action dict's parts are joined on the last axis, `server_metadata.action_keys` lists them; arrays that need pickle are refused; a server started with `--api-token` needs `RELIA_SERVER_TOKEN` set to it). `http://` POSTs a JSON observation and reads `actions`. A protected server on any transport: `RELIA_SERVER_TOKEN` (environment only, never printed) goes as GR00T's `api_token`, OpenPI's `Authorization: Api-Key` or HTTP `Authorization: Bearer`. `--stats <dataset, norm_stats.json or GR00T dataset>` also holds the actions to the training data: a different action width, or actions past the training range by more than `--stats-margin` (default 0.25 of each span), fails, naming the worst dimension (a missing denormalization or degrees for radians). `--wait 120` keeps trying while a server you just started is still loading (not counted in the latency; a refused token, a rejected observation or a bad URL still fails at once). `--obs` as a list of consecutive observations (one episode, spaced by the actions played per chunk) also measures the jump from each chunk to the next against the usual step inside a chunk (`chunk_jumps`); a working policy can jump 5 to 27 times its usual step, so nothing fails unless `--max-boundary-jump RATIO` sets a limit (exit 2 if the limit can't be checked). Without `--obs` it sends a small synthetic observation, which a real policy usually rejects (exit 2 says so) | 0 pass, 1 a check failed, 2 unreachable, timed out, an error reply or bad input |
| Before a real-arm session | `relia check-robot`, `relia check-calibration <json>` (or `auto`: the only calibration lerobot saved; or a robot id such as `follower`; `--against <recorded.json>`: compare with the calibration the demos were recorded with, any arm), `relia check-view <dataset> --capture 0` (`--sim-ref` when the dataset was recorded in a simulator), and before the first scripted pick `relia check-pose --out <dir>` then `relia replay-scripted --out <dir>` | 0 pass, 1 a warning (check-view: 2 bad input or no sim extra) |
| Every session, automatically | `relia guard --calibration <json> --calibration-ref <recorded json> --ref-image ref.png --capture 0 -- <your command>` (a live frame of another size is resized; also `--policy`, `--eval-cmd`; `--force` overrides; no command: a gate; `--json` when nothing starts; `--markdown` for a checklist card in gate mode). Simpler: after recording, `relia guard --save-ref <dir> --calibration <json> --capture 0` keeps both as a snapshot (never replaced without `--force`), then `relia guard --ref <dir> --calibration <json> --capture 0 -- <your command>` each session. `--calibration auto` or a robot id works here too. Several cameras: name each, `--capture front=0 --capture wrist=1`, with both `--save-ref` and `--ref`. A covered, dark or blank frame gets one plain warning. For a policy trained in simulation, `--ref-image render.png --sim-ref` (also with `--save-ref`, which remembers it, and on `check-view <simulated dataset>`) compares only where things are, not light, colour or texture; say so when you report a pass. `--server <url> --fps 30 --chunk-size 50` (or `--deadline-ms`; `--server-obs`, `--server-n`, `--server-timeout`, `--server-stats`, `--server-wait`) also probes a remote policy server as `check-server`; in `--json` its entry carries `latency_ms`, `deadline_ms`, `action_shape`, `problems`. With `--save-ref <dir> --server <url>` the snapshot keeps the server's contract (nothing is written if the server fails its check); `--ref <dir> --server <url>` blocks when `protocol`, `action_shape` or `action_keys` changed, and adds `server_diff` (each `field`, `saved`, `now`, `blocking`) and `baseline_p95_ms` | the command's own code when it starts; 1 a check blocked it; 2 bad input |
| Rows from elsewhere (lerobot-eval, inspect-robots, AI2 vla-evaluation-harness `.sqlite` or `*_aggregate.json`, NVIDIA IsaacLab-Arena `episode_results*.jsonl` or its folder (`progress.overall_score` becomes the score), a CSV) | `relia import <path> --name <run> --out <dir>` (`--benchmark <name>` picks one benchmark of a multi-benchmark harness recording) | 0, 2 bad input or no episodes |
| inspect-robots logs, without leaving inspect-robots | `inspect-robots analyze relia <log.json>... --json --out <dir>` (writes `reliability-card.md`; operator re-judgements count; a partial-credit rubric adds mean scores with 95% intervals: `runs[].mean_score`, `head_to_head.score`, `rank_score`) | inspect-robots' own |
| Is B better than A | `relia compare <a> <b> --json` (`--markdown` instead: a paste-ready card for a PR or model card, with `--by-task` and `--sequential` too; rows, or an evaluation output read directly: lerobot-eval folder, inspect-robots log, vla-evaluation-harness file, IsaacLab-Arena results, CSV; a multi-benchmark recording needs `relia import --benchmark` first) `completeness` in the JSON (compare, gate, report, transfer) counts episodes that left no result and gives the `worst_case` rate if they had all failed: pass its `warnings` on with the verdict | 0 verdict printed, 2 no shared cell or bad input |
| Several checkpoints, same seeds | `relia pick`, `relia rank --json` (`--markdown`: a paste-ready leaderboard table; `--metric score` ranks on mean partial credit; a policy with no score is exit 2) | 0, 2 bad input |
| Sim results and real-robot results of the same checkpoints | `relia transfer --pair <name>=<sim>:<real> --pair ... --json` (or one checkpoint with `--sim <path> --real <path>`; `--markdown`: a paste-ready Sim-to-Real Transfer Card; `--metric score` for mean partial credit): the gap per checkpoint, and whether sim's ranking holds on the real robot (new: not yet tried on real-robot results, so say so when you report it). For a person without a terminal, the same report in the browser: https://reliarobotics.com/transfer/ | 0 any result, a rank reversal included, 2 bad input |
| Two policies, run until clear | `relia race` (sim), `relia race-eval` (two lerobot-eval commands), `relia race-real` (an arm, with a person) | 0, 2 bad input |
| First run of a policy in sim | `relia check --policy <ckpt> --env <env> --task <task>` (loads it, runs 2 episodes, checks known traps, estimates the time) | 0, 2 bad input |
| Run one policy through stress cells | `relia run --policy <ckpt> --env <env> --task <task> --name <run> --out <dir>` | 0, 2 bad input |
| Scripted demos on the simulated SO-101 | `relia sim-demos --out <dir>` | 0, 2 bad input |
| CI: block a regression | `relia gate <main rows> <candidate rows> --json` (rows or an evaluation output, as compare; `--metric score` gates on mean partial credit in [0, 1], and a side with no score is exit 2; the GitHub Action takes `metric: score`; `--markdown` instead of `--json` prints a paste-ready card for a merge request in another CI) | 0 pass, 1 a clear regression, 2 bad input (no shared cell included) or crash |
| Do stored rows still reproduce | `relia verify <rows> --batches 10` | 0 reproduced, 1 some differ, 2 bad input |
| After deployment | `relia drift <rows> --baseline <run> --json` (`--metric score`: mean partial credit in [0, 1], rows without a score count 1/0 by success; `--baseline-rate` is then a mean score; `--markdown` for a paste-ready card) | 0 no alarm, 1 alarm, 2 bad input |
| A page to share | `relia report <rows...>`, or `--markdown` for a card, `--json` for data; `--metric score` for mean partial credit | 0, 2 bad input |
| Check failure labels | `relia review <run>` (a local page; a person confirms or relabels), `relia relabel <episodes.jsonl>` (recompute from stored rewards) | 0, 2 bad input |

For `compare`, `gate` and `drift`, exit 1 only ever means a measured result (gate: a clear
regression; drift: an alarm),
and bad input or a crash is exit 2, so a broken pipeline never reads as a regression. For
`check-demos`, a bad path, a missing camera or too few demos is exit 2 too, never 1. Other
commands can also exit 1 on bad input: those print a line starting `relia:` on stderr, so check
for it before treating exit 1 as a finding. A crash (an unexpected error) in any command is exit 2,
with `relia <command> crashed: ...` on stderr (a JSON error with `--json`) and the traceback.

## JSON output

- `relia compare A B --json`: `run_a`, `run_b`, `axis`, `severity`, `paired`, `n_a`, `n_b`,
  `k_a`, `k_b`, `rate_a`, `rate_b`, `ci_a`, `ci_b` (95% Wilson), `diff` (B − A), `diff_ci`,
  `verdict` (`B better`, `A better`, `can't tell yet`, `no meaningful difference`),
  `p_value`, `episodes_needed` (per policy, when undecided), `sentence`, `pairing`,
  `notices`, `setup_differs`, `sim_to_real` (a paired sim run against an arm run: per-placement
  counts, else null).
- `relia compare A B --by-task --json`: `run_a`, `run_b`, `mode` (`by_task`), `correction`
  (`bonferroni`), `tasks` (each `task`, `n`, `k_a`, `k_b`, `diff`, `diff_ci`, `verdict`),
  `notices`, `setup_differs`. Exit 2 when the runs share no task at baseline.
- `relia compare A B --sequential --json`: `run_a`, `run_b`, `mode` (`sequential`), `axis`,
  `severity`, `pairs_used`, `pairs_total`, `stopped_at` (null if undecided), `e_value`,
  `verdict`, `sentence`, `repeat_note` (when pairs replay starting states, else null),
  `notices`, `setup_differs`. `--by-task` and `--sequential` don't combine (exit 2).
- `relia compare A B --metric score --json` (partial credit: each row's `score` in [0, 1], success
  as 1/0 where none was recorded): `metric` (`score`), `mean_a`, `mean_b`, `diff`, `diff_ci`
  (Student t, an approximation from about 30 pairs), `verdict`, `episodes_needed`, `sentence`,
  `pairing`, `score_fallback` (`a`, `b`: rows that recorded no score), `notices`,
  `setup_differs`. With `--sequential`: the sequential fields plus `metric` and `score_fallback`;
  its betting e-process is anytime-valid.
- `relia compare A B --by-task --metric score --json`: the `--by-task` fields plus `metric`
  (`score`) and `score_fallback`; each task has `mean_a`, `mean_b`, `n`, `diff`, `diff_ci`
  (Student t, corrected for all tasks at once), `verdict` and `note` (why too few episodes can't
  be judged, else null). Baseline episodes only: exit 2 with `--axis`, when the runs share no
  task, or when a side recorded no score at all.
- `relia report RUNS... --json` (stdout, or `--out FILE`): `schema_version` (1), `relia_version`,
  `metric` (`success`, or `score` with `--metric score`),
  `inputs` (each `path`, `run`, `episode_count`, `sha256`, `hashed`), `reviews_files` (each
  `path`, `sha256`: the person verdicts read), `synthetic`, `notices`,
  `runs` (each `run`, `task`, `policy`, `episodes`, `baseline` {`k`, `n`, `rate`, `ci_95`},
  `published` {`rate`, `inside_ci`} or null, `stress` per axis {`breaking_point`, `curve`},
  `failures` {`label_source`, `not_labelled`, label counts per condition}, `reviews`
  {`reviewed`, `agreed`, `accuracy`, `ci_95`, `left_out_fitted`, `per_label`} or null,
  `envelope` or null), `comparisons` (each `run_a`, `run_b`, `task`, `paired`, `cells` with
  `diff`, `diff_ci`, `p_value`, `more_trials`, `verdict`, `sequential`; `setup_differs`),
  `not_checked`. With `--metric score`: each run adds `baseline_score` {`n`, `mean`, `ci_95`
  (Student-t, null under 2 episodes), `no_score`} and each compared cell `score` {`paired`,
  `n_a`, `n_b`, `mean_a`, `mean_b`, `diff`, `diff_ci`, `verdict`, `episodes_needed`,
  `sentence`}; a run with no score at all exits 2. Keys sorted, no clock: the same rows give the
  same bytes. Errors: exit 2 with `verdict` `error`; `--json` with `--markdown` exits 2.
- `relia gate MAIN CANDIDATE --json`: `verdict` (`pass`, `fail`, `error`), `exit_code`,
  `metric` (`success` or `score`), `cells` (one per shared axis and severity: `cell`, `n_main`,
  `n_candidate`, `k_main`, `k_candidate`, `rate_main`, `rate_candidate`, `diff_ci`, `verdict` =
  `regression`, `better`, `unsettled` or `ok`, `episodes_needed`; under `--metric score`
  `mean_main` and `mean_candidate` replace the counts and rates, and `diff_ci` is null when a
  side has fewer than 2 episodes), `lines`, `notices`, `setup_differs`.
- `relia drift ROWS --baseline RUN --json` (or `--baseline-rate 0.85`): `verdict` (`alarm`,
  `ok`, `error`), `exit_code`, `alarm_at` (episodes seen when it fired, else null), `e_value`,
  `threshold` (1/alpha), `baseline`, `n`, `successes`, `rate`, `ci` (95% Wilson), `sentence`,
  `notices`, `metric`, `score_notes` (rows counted 1/0 by success for want of a score); under
  `--metric score` also `mean_score`, and `ci` is the mean score's 95% t interval (null below 2
  episodes).
- `relia check-eval "<command>" --json`: `verdict` (`ok`, `warnings`, `error`), `exit_code`,
  `policy`, `warnings` (`issue`, `text`, `line`), `notes` (same fields: open lerobot bugs worth
  reporting that don't change this run's number, and don't count as warnings).
- `relia rank A B ... --json`: `rows` (`rank`, `policy`, `n`, `mean`, `ci`, `rank_range`,
  `separated`, `gap_ci`), `clearly_ahead`, `total_pairs`, `paired`, `same_groups`, `skipped`,
  `notices`, `seeds_assumed` (a lerobot-eval run recorded no seeds: pairing is by episode order),
  `metric` (`success`, or `score` with `--metric score`: `mean` is then mean partial credit in [0, 1]),
  `score_notes` (with `--metric score`: how many of a policy's rows had no score and counted 1/0).
- `relia transfer --pair NAME=SIM:REAL ... --json`: `metric`, `checkpoints` (`name`, `sim` and
  `real`: each `run`, `tasks`, `n`, `k`, `rate`, `ci`, or `mean` and `ci` under `--metric score`;
  `gap` = real minus sim, `gap_ci`, `gap_verdict` = `real lower`, `real higher`,
  `no meaningful difference` or `can't tell yet`), `pairs` (`a`, `b`, `status`, `sim` and `real`:
  each `diff` (b minus a), `diff_ci`, `verdict`, `paired`, `n_a`, `n_b`; `real_trials_needed` per
  checkpoint, null when it can't be estimated, `sentence`; an interval of [-1, 1] means too few
  scores to know their spread), `counts` per status, `notes`, `notices`. `status`: `confirmed`,
  `flipped`, `underpowered_real`, `real_tie` or `sim_tie`.
- `relia check-server URL --json`: `verdict` (`ok`, `failed`), `exit_code`, `transport`
  (`http-json`, `openpi-ws`, `groot-zmq`), `server_metadata`, `calls`, `warmup`, `latency_ms` (`p50`, `p95`,
  `p99`, `max`), `deadline_ms`, `action_shape`, `distinct_outputs`, `sensitivity_checked`,
  `synthetic_probe`, `problems`, `chunk_jumps` (`checked`, else `reason`; `limit`, `boundaries`,
  `played`, `worst` and `per_dimension`: each `name`, `jump_max`, `usual_step`, `ratio`, `on_off`: two values only, never `worst`); with `--stats`, `action_bounds` (`ok`, `expected_dim`, `got_dim`,
  `out_of_range`: worst first, each `name`, `got_min`, `got_max`, `lo`, `hi`).
- `relia check-demos DATASET --json`: the dataset check, episode indices included.
- Errors with `--json` print `{"verdict": "error", "exit_code": 2, "error": "..."}` on stdout.

## Rules for what you report

- Quote every rate as k/n with its 95% interval, never a bare percentage.
- Say whether a comparison was paired (same seeds) and how many pairs.
- Say sim or real arm for every number.
- `notices` is not empty when rows are made up (`relia demo`, a fake robot): say so first.
- A gap between two checkpoints is about those weights. Training-seed variation is not checked
  unless each side has two or more training seeds; don't call it a data or recipe effect.
- `can't tell yet` is an answer: report `episodes_needed` instead of picking a winner.
- Say what was not checked (stress axes not run, a real arm, other seeds).
