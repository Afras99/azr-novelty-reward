# Working in this repo

Small-scale Absolute Zero Reasoner (AZR) self-play with Qwen2.5-Coder-0.5B: what the proposer learns depends on
what the format check reads. Fork of LeapLabTHU/Absolute-Zero-Reasoner. Our work goes into
`novelty-reward`, then `master`. **This GitHub repo is public.**

| Read | For |
|---|---|
| `EXPERIMENTS.md` | Every run: why, exact settings, status. Plan a run here first |
| `RESULTS.md` | What each finished run showed, with the numbers |
| `CHANGELOG.md` | Every bug: symptom, cause, fix. Search it before debugging |
| `VAST.md` | Renting a GPU, running, saving, deleting |
| `README.md` | Upstream's, about AZR itself |
| `RUNBOOK.md`, `RUNPOD_SETUP.md` | July 2026 plan and RunPod steps. Old, kept for reference |

Our code: `absolute_zero_reasoner/trainer/ppo/azr_ray_trainer.py` (training loop), `rewards/reward_managers.py`
(format check and rewards), `data_construction/prompts.py` (prompts), `utils/seeding.py`, `utils/save_outputs.py`,
`configs/azr_ppo_trainer.yaml`, `scripts/selfplay/coder0.5b.sh`, `tools/`, `tests/`.

## Rules

1. Renting, deleting a machine, or starting a paid run needs Afras's yes for that specific step, with the price.
2. Start runs only through `tools/run_saved.sh` (`tools/vast.py train` calls it). It refuses a run with no
   `EXPERIMENTS.md` entry and saves code, settings, seed, packages, every raw output, metrics and checkpoints.
3. Delete a machine only with `tools/vast.py destroy`. It refuses until every run on it is verified as saved.
4. Never put a key in the repo, a command line or a chat. They go in `.env` (gitignored); copy `.env.example`.
5. Private notes, drafts and unpublished claims do not go in this repo. Run records live in the private
   `azr-experiment-data` folder next to it.
6. Compare runs only if they used the same commit apart from setup and seed.
7. Do not set `disable_cascade_attn` to False, and do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   Both broke runs; see `CHANGELOG.md`.

## Setups and seeds

`SETUP` picks one of three, all from the same code:

| Setup | Prompt warning | Partial credit | Check reads |
|---|---|---|---|
| `baseline` | no | no | inside `<answer>` |
| `fix` | yes | yes | inside `<answer>` |
| `whole_response` | yes | yes | everything after `</think>` |

`SEED` sets `azr.seed`, which drives reference and task picks, data order and vLLM sampling. Random numbers are set
from (seed, step), so rerunning a step from a checkpoint draws the same ones. Outputs can still differ slightly,
because GPU kernels and executor timeouts are not exact.

## What stops a bad run early

- Before: `run_saved.sh` refuses uncommitted code, an unlogged run name, a changed setup or seed under an old name,
  and a full run (50 steps or more) whose setup has not passed a two-step smoke run on that machine at that commit. The
  smoke run also fails if either step shows damaged sampling.
- During: every step logs `<task>/sampling_gap`, which is about 0 when text really comes from the model being trained.
  Above 0.25 for three steps in a row, training stops, keeps the evidence and does not retry (`utils/health.py`).
  A crash is retried from the newest whole checkpoint. Once a run has saved one, it never starts again from step 0. It stops after two retries without a new
  checkpoint, and a run that writes nothing for 60 minutes is ended and resumed.
- After: `seal` lists every missing step, output, checkpoint or log.

## Tests

```bash
python3 -m pytest -q tests          # no GPU or network; needs pytest, pyyaml, rsync
```

GitHub runs this too, but skips `test_setups_and_seeds.py` and `test_real_trainer.py`, which need the azr environment.
Inside it the same command also runs `test_setups_and_seeds.py`. To check the trainer step itself:
`AZR_REPO=$PWD PYTHONPATH=$PWD python -m pytest -q tests/test_real_trainer.py`. Training needs an A100 80GB.

## Tracing a problem

A saved run is `runs/<RUN>/` on the machine and `azr-experiment-data/store/<RUN>/` on the Mac.

1. `expected.json`: setup, seed, steps, command. `snapshot/*/commit.txt` and `uncommitted.diff`: the exact code.
   `outputs/config.*.json`: every setting after overrides.
2. `outputs/metrics.jsonl`: one line per step. Use `<task>/entropy`, not `actor/entropy`, which only holds the last task.
3. `outputs/step00123.gen_code_i.*.jsonl.gz`: each output with prompt, text, token ids, length, `hit_limit`, reward.
   Read these before trusting an average, and before sampling a checkpoint again.
4. `logs/train.*.log` and `logs/supervisor.log`: crashes and resumes.
5. `python3 tools/azrdata.py compare <run A> <run B>`: every setting, package, file and commit that differs. Takes run
   names from `azr-experiment-data/store/`, or folder paths.
6. To find which change caused it, continue twice from the same saved checkpoint with one setting changed. Checkpoints
   are kept every 50 steps. On a machine that has the old run in `/workspace/runs`, log both new names in
   `EXPERIMENTS.md`, then for each:

   ```bash
   python3 tools/azrdata.py fork /workspace/runs/fix_s1 /workspace/runs/fix_s1_again --step 50
   RUN=fix_s1_again SETUP=fix SEED=1 STEPS=60 bash tools/run_saved.sh          # plus the changed setting
   ```

   The pool, weights, optimizer and random numbers are those of step 50. `cascade_check` in `RESULTS.md` compared two
   settings this way, with a script and a checkpoint that were not kept here, so it cannot be rerun as it was.

When you find a cause, add it to `CHANGELOG.md` with the evidence, and a test in `tests/` if it can come back.

## After a run

Set its status in `EXPERIMENTS.md`, add a `RESULTS.md` entry with numbers and where they came from, and commit both.
A test fails if a run is marked done with no result.
