# relia commands

Every command, grouped by job. Each works after `uv tool install relia-robotics` (or `pip install
relia-robotics` in a virtual environment; Python 3.12 or newer, no GPU) unless its group says it
needs the simulator extra, `relia-robotics[sim]`: torch, lerobot 0.7.0 and the PushT and ALOHA
simulators, on Python 3.12 or 3.13. From a clone of the repository, run `uv sync` (add
`--extra sim`) and put `uv run` in front. Every command has `--help`.

## Audit datasets and eval commands

`check-demos` without `--stats-only` reads the episodes through lerobot, and `race-eval` runs
`lerobot-eval`: both need `[sim]`. The rest need nothing extra.

```bash
relia check-demos <dataset dir or owner/name>  # before training: contradictory or cut-off demos
relia check-demos <before> --compare <after>  # contradiction shares and action ranges, before -> after
relia check-demos <dataset> --json  # the same as JSON, with the episodes to look at first
relia check-demos <dataset> --camera all  # every camera in one run: each finds its own look-alikes
relia check-demos <dataset dir> --videos-only  # LeRobot v2.1 or v3.0: episodes whose video is longer or shorter than their rows (more than 2 frames), per camera; the silent shift of a v3.0 -> v2.1 cut with ffmpeg -ss ... -c copy (Isaac-GR00T #828). Needs ffprobe or OpenCV (v3.0: pyarrow too), no lerobot; the full run includes it; not found: a shift that keeps the length
relia check-demos <dataset> --stats-only  # metadata only, no lerobot or torch: near-zero std, missing or broken stats, flat quantiles (pi05), integer or bool policy features (lerobot #5852), bad names, blank or black cameras, camera stds their own quantiles rule out (lerobot #3697) (full runs check these too); only what lerobot normalizes is held to its normalizer: cameras, observation.* and action. A LeRobot v2.1 dataset has no meta/stats.json: its meta/episodes_stats.jsonl is combined as lerobot's own v3.0 converter does (`format` says lerobot-v2.1); it stores no quantiles, so the checks that need them are left out, and the report says which ran
relia check-demos <dataset> --stats-only --markdown   # a paste-ready Markdown card for a PR, issue or Hub card; also on full runs, check-server and guard (gate mode: no command, no --save-ref); same exit codes; not with --json (exit 2)
relia check-demos assets/<config>/norm_stats.json --stats-only  # an OpenPI norm_stats.json (or its folder): near-zero std, NaN, flat or inverted q01/q99, mismatched lengths; trailing all-zero padding to the model's width is skipped
relia check-demos <groot_dataset> --stats-only  # an Isaac-GR00T meta/stats.json + meta/modality.json: traps named by slice (action.gripper[5]): an action that never moves (a policy can't move it; fine if it should stay still), a range so small that noise fills it, motion lost between equal q01 and q99 (N1.7 normalizes by percentiles), NaN, slices outside the vector. A state that never moves is fine: GR00T gives the model a fixed value for it. No image stats expected; before GR00T has written stats.json, meta/episodes_stats.jsonl is read instead
relia check-demos https://huggingface.co/datasets/<owner>/<name> --stats-only  # a pasted Hub link works wherever a Hub id does (also /tree/<revision>; check-eval takes https://huggingface.co/<owner>/<name> and says lerobot needs the id); a Hub dataset with meta/modality.json is read as GR00T; any other host, a user, a port or '..' exits 2 before any request
relia check-demos <dataset> <dataset> ... --stats-only  # a training mixture (LeRobot, OpenPI and GR00T mixed): one summary, a Dataset | Format | Status | Findings table with --markdown, {"datasets": [...]} with --json; exit 2 if any input can't be read, 1 if any has a trap
relia check-eval 'lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero'  # known traps, before it runs; image size and camera checks know libero, aloha, pusht, metaworld (renders 480x480 whatever is asked, lerobot #5830) and robocasa (256x256, cameras from --env.camera_name)
relia check-eval '<lerobot-eval command>' --markdown  # the same check as a paste-ready card for a PR or issue: policy, env, each trap with its lerobot issue link, notes apart; exit codes as above (--strict exits 1 on a trap)
relia import <lerobot-eval output dir> --name pi05 --policy <checkpoint> --env libero \
  --out runs/pi05 --seed 1000   # judge lerobot-eval runs (LIBERO, any benchmark): compare, gate, report
relia import logs/run.json --name pi05_arm --out runs/pi05_arm   # an inspect-robots EvalLog (real or sim)
inspect-robots analyze relia logs/a.json logs/b.json --out cards   # the same verdicts inside inspect-robots: intervals, paired verdict, rank, card; a partial-credit rubric (any score strictly between 0 and 1) adds each run's mean score with a 95% interval (data runs[].mean_score, score_ci), a mean-score head-to-head (head_to_head.score) and a rank on mean score (rank_score), next to the success ones
relia import episodes.csv --name mine --out runs/mine   # any per-episode CSV: success, optional seed, task, axis, severity, label
relia import recording-<eval_id>.sqlite --name oft --out runs/oft   # AI2 vla-evaluation-harness (or its <benchmark>_aggregate.json); --benchmark picks one of several
relia import arena_out/ --name gr00t --out runs/gr00t   # NVIDIA IsaacLab-Arena: every episode_results[_rebuild<N>][_rank<M>].jsonl under the folder (report/ skipped); task = job_name (else the folder); pairs on (task, rebuild, rank, env_id, episode_in_env), assuming the same Arena seed and number of envs; progress.overall_score becomes the [0, 1] score for --metric score; episodes with a null success are left out with a note
relia race-eval --a "lerobot-eval <A's flags>" --b "lerobot-eval <B's flags>" --env libero \
  --out runs/race_ab --chunk 10 --max 200   # lerobot-eval on the same seeds until the test decides
```

In CI, before a training job, the audit-datasets Action runs `relia check-demos --stats-only
--markdown` on one dataset per line (local folders, `norm_stats.json` files, Hub ids or links;
globs for local paths) and fails the job on findings or bad input
([action.yml](../actions/audit-datasets/action.yml)):

```yaml
- uses: stock-code/relia/actions/audit-datasets@main
  with:
    datasets: |
      <owner>/<dataset>
      assets/<config>/norm_stats.json
```

The `verdict` output is `clean` (exit 0), `findings` (exit 1) or `error` (exit 2: an input that
can't be read is never reported as clean); `markdown` is the card, one table row per dataset, or
the error, and goes to the job's step summary too.

The check-eval Action does the same for a `lerobot-eval` command, before the job that needs a GPU:
it runs `relia check-eval --markdown` on the command, reading only the checkpoint's `config.json`,
and never runs the command itself ([action.yml](../actions/check-eval/action.yml)):

```yaml
- uses: stock-code/relia/actions/check-eval@main
  with:
    command: |
      lerobot-eval --policy.path=<owner>/<checkpoint> \
        --env.type=libero --env.task=libero_spatial
    strict: true   # the default: a trap fails the step; false only reports it
```

The `verdict` output is `pass`, `traps` (exit 1, or 0 with `strict: false`) or `error` (exit 2: a
command or a checkpoint relia couldn't read, never reported as a pass); `markdown` is the card or
the error, in the step summary too. Give one command per step, with its values written out: shell
variables are not expanded.

## Compare, rank and gate in CI

```bash
relia demo --out runs/demo   # no data yet: two synthetic runs, their compare and gate verdict and a report in seconds (no GPU, no torch)
relia compare runs/act/episodes.jsonl runs/act_replan50/episodes.jsonl   # says if paired; --shared pairs on the seeds both share
relia compare runs/a runs/b --metric score   # partial credit: mean score in [0, 1] per row (a CSV score column, an inspect-robots progress scorer); rows without one count success as 1/0, and it says how many; --sequential works on scores too
relia compare arena_a/ arena_b/ --by-task --metric score   # which tasks gained or lost partial credit: per task both means, paired episodes, the change with an interval that holds for all tasks at once, and a verdict; --json and --markdown too; baseline episodes only; a side with no score at all is exit 2
relia compare runs/a runs/b --markdown   # the verdict as a paste-ready card for a PR, issue or model card: both rates with 95% intervals, the change, pairing; also with --by-task (a Task | Run A | Run B | Change | Verdict table), --sequential and --metric score; same exit codes; not with --json (exit 2)
relia gate runs/act/episodes.jsonl runs/act_replan50/episodes.jsonl   # CI: exit 1 on a clear regression
relia gate --main runs/pick_*/act/episodes.jsonl --candidate runs/pick_*/act_v2/episodes.jsonl  # every stress cell in one pass
relia gate arena_main/ arena_pr/ --metric score   # gate on mean partial credit in [0, 1] (IsaacLab-Arena's progress.overall_score, a scorer's value): fails when a cell's family-wise interval of the mean score change is below zero; rows without a score count by success, a side with none is exit 2
relia gate runs/main runs/pr --markdown   # the verdict as a paste-ready card for a merge request in any CI (GitLab, Buildkite, Jenkins) or an issue: a Cell | Current | Candidate | Change (family-wise CI) | Verdict table, the setup and missing-score notes; --metric score too; same exit codes; not with --json (exit 2)
relia rank runs/*/episodes.jsonl   # 3+ policies: rank ranges, which gaps are real; also evaluation outputs (relia rank ckpt20k/ ckpt40k/ ckpt60k/) or one scores CSV (--policy-col, --score-col)
relia rank arena_a/ arena_b/ arena_c/ --metric score   # rank on mean partial credit in [0, 1] (IsaacLab-Arena's progress.overall_score, a CSV score column); rows without a score count 1/0 by success, with a note; a policy with none is exit 2; not with a scores CSV (--score-col picks its column)
relia rank runs/*/episodes.jsonl --markdown   # the ranking as a paste-ready table: Rank | Policy | rate or mean score (95% CI) | n | Rank range | Gap to next, with the pairing and different-tasks notes; CSV mode and --metric score too; not with --json (exit 2)
relia transfer --sim runs/sim_act --real runs/real_act   # how far sim is from the real robot: both rates with 95% intervals (never pooled) and the gap, real minus sim, in points; reads what compare reads, baseline episodes only
relia transfer --pair act=runs/sim_act:runs/real_act --pair act_v2=runs/sim_v2:runs/real_v2   # 2+ checkpoints: does sim's ranking hold on the real robot? each pair is confirmed, flipped (a rank reversal), underpowered_real (with the real episodes a gap as large as sim's takes), real_tie (no gap larger than 5 points) or sim_tie; always exit 0 for a result, 2 for bad input; --metric score for partial credit; --markdown for a paste-ready card, or --json
relia drift runs/deployed --baseline runs/accepted   # after deployment: exit 1 when success drops
relia drift arena_out/ --baseline runs/accepted --metric score   # the same on mean partial credit in [0, 1] (IsaacLab-Arena progress): catches progress falling while every episode still succeeds; --baseline-rate is then a mean score; a run with no score is exit 2, and so is a baseline whose scores have no spread below 30 episodes
relia drift runs/deployed --baseline-rate 0.85 --markdown   # the verdict as a paste-ready card: baseline, episodes watched, rate or mean score with its 95% interval, e-value, where it alarmed; --metric score too; same exit codes; not with --json (exit 2)
relia report runs/act/episodes.jsonl --out report.html --published act=0.83
relia report runs/act/episodes.jsonl --markdown   # paste-ready card for a model card or PR
relia report arena_main/ arena_pr/ --markdown --metric score   # mean partial credit in [0, 1] with 95% intervals and score verdicts (as compare and gate --metric score); a run with no score at all exits 2, rows without one count 1/0 by success
relia report runs/act runs/act_v2 --json --out bundle.json   # the report as data for CI archives and audits: rates with intervals, breaking points, labels, person-checked accuracy, verdicts, input sha256, what was not checked; same rows, same bytes
relia compare old_eval/ new_eval/   # compare, gate, report and drift also read evaluation outputs directly: a lerobot-eval folder or eval_info.json, an inspect-robots log, a vla-evaluation-harness .sqlite or *_aggregate.json, an IsaacLab-Arena results folder or episode_results*.jsonl, a CSV
relia report runs/pick_*/act/episodes.jsonl --combine --out report.html  # one run per cell folder (relia pick)
```

**Episodes that left no result.** A rate over the finished episodes is too high when the others
were mostly failures. `import`, `compare`, `gate`, `report`, `transfer`, `rank` and `drift` say so
when a file shows it, with the rate it would be if all the missing ones had failed. The recorded
k/n, the verdict and the exit code never change. `--json` has the numbers under `completeness`
(`import`, `rank` and `drift` say it in words only). What is looked for:

- **No result:** inspect-robots trials that ended in an error or got no score, IsaacLab-Arena
  episodes with no outcome or a gap in an env's numbering, vla-evaluation-harness work that never
  finished, a lerobot-eval summary that counts more episodes than it lists. A run that says it did
  not finish is named even when the number isn't known.
- **Tasks far behind:** when at least half of three or more tasks have the same number of episodes,
  any task under 80% of it.
- **Uneven parallel envs:** IsaacLab-Arena envs whose episode counts differ by more than one while
  successes ended sooner than failures. A harness that stops at the first N episodes to finish
  leaves this trace, and drops slow failures (Isaac-GR00T #814). One that lets every started episode
  finish can leave it too, so relia asks which it was. In a simulation of the first kind (true rate
  50%, 8 envs, 50 episodes) the recorded rate averaged 53.5% and 991 of 1,000 runs were flagged;
  with a fixed quota per env, none were.

Not found: episodes dropped by a tool that keeps no trace of them, such as a CSV without their rows.

In another repository's CI, the composite Action runs `relia gate` and fails the job only on a
clear regression ([action.yml](../action.yml)):

```yaml
- uses: stock-code/relia@main
  with:
    main: runs/main/episodes.jsonl
    candidate: runs/candidate/episodes.jsonl
    metric: success   # or score: mean partial credit in [0, 1]
```

`main` and `candidate` take what `relia gate` reads: relia rows, a lerobot-eval output, an
inspect-robots log, a vla-evaluation-harness `.sqlite` or `*_aggregate.json`, an IsaacLab-Arena
results folder, or a per-episode CSV. For per-cell `relia pick` folders, give one path or glob per
line; the `verdict` output is `error` on bad input, an unknown `metric` included. The job's
step summary (and the `markdown` output) shows the `relia gate --markdown` card (a table of each
cell's change and verdict) and, for each run, a table of its success rates with 95% intervals from
`relia report --markdown`; on bad input it shows the error, never a table. With `metric: score`
the tables show mean scores. It needs no token.

## Real robot (SO-101)

`check-robot`, `check-calibration` and `guard --calibration` need nothing extra; driving the arm
needs `[sim]`. The camera checks need OpenCV: the `[camera]` extra from relia 0.1.6
(`pip install "relia-robotics[camera]"`), or on 0.1.5 `--with opencv-python --with pillow`.

```bash
relia check-robot --policy <checkpoint> --camera front=0 --camera wrist=1   # inputs it trained on?
relia check-calibration <calibration.json>   # SO-101 zeros where the simulator's are?
relia check-calibration auto   # or a robot id (follower, so_follower/follower): looked up where lerobot-calibrate saved it; also for guard --calibration
relia check-calibration <calibration.json> --against <recorded.json>  # any arm: moved since the demos were recorded?
relia check-view <training dataset> --camera front --capture 0   # camera or light moved since training?
relia guard --calibration <calibration.json> --calibration-ref <recorded.json> --ref-image ref.png --capture 0 \
  -- lerobot-record <your flags>   # all checks first; your command starts only if they pass (exit 1 if not)
relia guard --ref-image render.png --sim-ref --capture 0 -- <your command>   # a policy trained in simulation: does the real camera sit where the simulator's does? Only where things are is compared (3% shift, 3° tilt, 5% zoom), from edges; brightness, colour and texture are not, and the report says so (plain, `mode` in --json, --markdown). A camera that is covered (all of it, or a third or more where the render shows something), blank or frozen still fails, and so does a view that can't be lined up with the render or a scene too plain to tell. Pose the arm as in the render, and render at the camera's shape
relia guard --save-ref setup --live-image render.png --sim-ref   # keep the render as the baseline; `--ref setup --capture 0` then compares it as a render without the flag
relia check-view <dataset recorded in simulation> --camera front --capture 0 --sim-ref   # the same against the first frames of a simulated dataset, when they all show one view; if the simulator moves the camera or the scene between episodes it says so and fails: use one render instead
relia guard --save-ref setup --calibration <calibration.json> --capture 0   # after recording: keep both as the baseline
relia guard --ref setup --calibration <calibration.json> --capture 0 -- <your command>   # each session: compare with it
relia guard --save-ref setup --capture front=0 --capture wrist=1   # several cameras: name each; --ref then checks every one (view (front), view (wrist))
relia guard --save-ref setup --server zmq://gpu:5555 --fps 30 --chunk-size 16   # also keep the policy server's contract: protocol, action shape, GR00T action keys, metadata, p95, deadline; an unhealthy server writes nothing
relia guard --ref setup --server zmq://gpu:5555 -- <your command>   # blocks when the protocol, action shape or action keys changed (a swapped checkpoint); metadata and p95 changes are reported; the saved deadline is reused unless --fps/--chunk-size/--deadline-ms is given
relia guard --ref setup --capture 0 --min-fps 25 -- <your command>   # also block a camera slower than 25 fps; a frozen camera (5+ identical frames in a row while it settles) always blocks, and --save-ref refuses it
relia guard --ref setup --calibration <calibration.json> --server ws://gpu:8000 --fps 30 --chunk-size 50 -- <your command>   # also probe the remote policy server as check-server does; a p95 over the chunk deadline, NaN/Inf, a changing shape or frozen actions block the command; unreachable: exit 2
relia check-server ws://<host>:8000 --fps 15 --chunk-size 10 --obs obs.json   # an OpenPI policy server (needs the [server] extra): p95 round trip within the chunk deadline (chunk_size / fps), actions finite, same shape, different for different inputs
relia check-server http://<host>:8000/act --deadline-ms 100 --obs obs.json   # any HTTP endpoint that takes a JSON observation and returns {"actions": [...]}
relia check-server http://<host>:8000/act --fps 50 --obs obs.json   # no --chunk-size: the deadline uses the chunk horizon in the server's reply (shape [H, D] or [1, H, D]; 16 actions at 50 fps = 320 ms), said in plain, --json (chunk_size, chunk_size_from: "server reply") and --markdown; it assumes the robot plays the whole chunk, so pass --chunk-size when it plays fewer; a reply with no one horizon ([D], a batch of several) exits 2
relia check-server zmq://<host>:5555 --fps 30 --chunk-size 16 --obs obs.json   # an Isaac-GR00T policy server (needs the [server] extra); obs.json in GR00T's nested form {"video": {...}, "state": {...}, "language": {...}}; the action parts are joined on the last axis; arrays that need pickle are refused
relia check-server ws://<host>:8000 --obs obs.json --stats <training dataset>   # also hold the actions to the training data (a LeRobot dataset, an OpenPI norm_stats.json or a GR00T dataset): a different action width, or actions past the training range by more than --stats-margin (default 0.25 of each span) fail, naming the dimension; guard takes it as --server-stats
relia check-server ws://<host>:8000 --obs obs.json --wait 120   # right after starting a server that takes a while to load: keep trying for up to 120 s while nothing answers yet, never counted in the latency; an answer (HTTP 401, 403, 400, a refused token) or a bad URL fails at once; still nothing: exit 2, saying how long it waited; guard takes it as --server-wait
relia check-server ws://<host>:8000 --obs episode.json --fps 15 --chunk-size 10   # episode.json: a list of consecutive observations from one recorded episode, spaced by the actions the robot plays per chunk (here 10). Each is sent once, unchanged, and the report adds how far each action jumps from the end of one chunk to the start of the next, against its usual step inside a chunk (`chunk_jumps` in --json). One observation can't show this: replies to it all start at the same moment. A jump alone is not a fault: a trained ACT policy that worked (16 of 20 in simulation, 95% interval 58 to 92%) jumped 10 times its usual step in its median episode (5 to 27 over the 20, 50 actions per chunk). Stop the list where the episode ends: a reset looks like a jump. An action with only two values, such as an open/close gripper, is listed but not judged. So nothing fails by default; --max-boundary-jump RATIO sets a limit, best taken from a checkpoint you trust
relia check-server ws://<host>:8000 --obs obs.json --fps 15 --chunk-size 10 --concurrency 3 --stagger-ms 20   # several robots on one server: after the usual calls from one client, 3 clients ask at once in each round, each 20 ms after the one before (without --stagger-ms: together). Fails on a p95 over the deadline, failed calls, another action shape, NaN, or a reply that belongs to another client's observation (`concurrency` in --json, with each client's own p95 and late replies). Observations are encoded before the clock starts here, so an HTTP server's times can be lower than the one-client ones, which include it. Replies are matched when the server gives the same observation the same actions twice; a policy that samples does not, and then only exact copies are found. Each client has its own connection (HTTP, websocket or REQ socket): one client object shared by several threads (openpi #1111) is not tested
RELIA_SERVER_TOKEN=<token> relia check-server zmq://<host>:5555 --obs obs.json   # a protected server: the token comes from the environment, never argv, and is never printed; sent as GR00T's api_token (zmq://), OpenPI's Authorization: Api-Key (ws://, as openpi-client's api_key) or Authorization: Bearer (http://); a refusal (Unauthorized, HTTP 401/403) says whether the variable is missing or wrong
relia check-pose --port <port> --out runs/pose   # needs [sim]; before the first scripted pick: each joint moved one at a time, checked against the simulator's pose (--robot so101-sim: the same check in simulation)
relia replay-scripted --robot so101 --port <port> --out runs/scripted-arm  # setup check, no policy
relia race-real --a <current> --b <candidate> --task "cube into bin" --out runs/cube \
  --robot so101 --port /dev/tty.usbmodem1 --camera front=0 --demos <training dataset>   # real arm: view checked first; you place and mark (--sheet sheet.html: printable grid)
relia race-real --a <current> --b <candidate> --task "transfer cube" --out runs/simab \
  --robot sim --sim-env aloha --sim-task AlohaTransferCube-v0   # same loop on lerobot's SimRobot
```

## Evaluate and stress-test

These run policies in the simulators, so they need `[sim]`.

```bash
relia check --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0   # 2 episodes, known traps, how long a full run takes here
relia run --policy lerobot/act_aloha_sim_transfer_cube_human --env aloha \
  --task AlohaTransferCube-v0 --name act --out runs/act --n 200 --n-stress 40
relia race --a <current policy> --b <candidate> --env aloha --task AlohaTransferCube-v0 \
  --out runs/race --max 500    # stops when the paired evidence decides
relia sim-demos --out <dataset dir> --n 100 --seed 7   # scripted picks on the simulated SO-101, saved as a LeRobot dataset to train on (--other-grip 0.3: a share of demos gripping another face)
relia pick --policy <ckpt 20k> --policy <ckpt 40k> --policy <ckpt 60k> --env aloha \
  --task AlohaTransferCube-v0 --out runs/pick   # before the robot: drops each checkpoint once beaten (--axis latency: under stress)
```

## Verify and review

`verify` reruns simulator rows (`[sim]`); `review` and `relabel` need nothing extra.

```bash
relia verify runs/act/episodes.jsonl   # rerun 3 stored batches; exit 1 if any row differs
relia verify runs/pick/ckpt/episodes.jsonl --batches 10  # so101-sim rows: rerun on stored placements
relia review runs/act          # confirm or relabel failures; the report shows rule accuracy
relia relabel runs/act/episodes.jsonl --dry-run   # after the failure rules change: how many stored labels the new rules would change; without --dry-run it rewrites the file
```

## Notes


Real robot sessions (SO-101 setup, the session flow, how many pairs to expect): [real-robot.md](real-robot.md).

Old Hub checkpoints need converting to lerobot 0.7's format first:
`uv run python scripts/migrate_checkpoint.py --pretrained-path <hub id> --output-dir <dir>`.
On macOS, ALOHA runs in the main process (relia does this for you).

**Linux (CI).** Checked on Ubuntu 26.04 arm64, CPU only. Install a C compiler and the headless
rendering libraries first (`apt install build-essential libegl1 libosmesa6 ffmpeg`) and set
`MUJOCO_GL=egl` (or `osmesa`). `--device auto`, the default, picks cuda, then mps, then cpu.
Rows reproduce on the machine that made them, not across machines: make the baseline and the
candidate on the same kind of machine before comparing them; `compare` and `gate` say when
they were not.

**Coding agents.** [`skills/relia/SKILL.md`](../skills/relia/SKILL.md) tells an agent which
command fits which moment, the exit codes, and what to report. `relia compare --json` and
`relia gate --json` print the verdict and its intervals as JSON, with the same exit codes.
