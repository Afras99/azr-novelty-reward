# Changelog / Debug Log

Chronological record of real incidents hit while standing up this project, root
causes, and fixes — so we (or a future agent) don't re-debug the same thing twice.
Most recent first. For the current high-level project status see
[EXPERIMENTS.md](EXPERIMENTS.md); for running on a GPU see [VAST.md](VAST.md).

---

## 2026-12-31 — Review before the reruns: crashes that would have cost a run

Found by reading and by running failures against stand-ins, not in a real run. Each has a test in `tests/`.

- **A crash while saving restarted training from step 0.** `remove_previous_ckpt_in_save=True` makes verl delete the old
  checkpoint before writing the new one, and verl starts from scratch without an error if the expected one is gone. Two
  are kept now, and `azrdata.py resume` picks the newest whole one before every attempt, or stops.
- **A cut-off final checkpoint counted as saved.** Only file names were checked. Now the files have to be complete.
- **Odd generated code could still stop training.** `ast.parse` raises `MemoryError` on thousands of nested operators and
  `ValueError` on null bytes, and `code_utils/checks.py` caught neither. The fix of 19 November covered partial credit
  only, and its test used code that never raised `MemoryError`. With repeatable seeds the crash would likely repeat.
- **The task pool was saved after the checkpoint, and not in one piece.** A crash in between lost up to 10 steps of it.
- **The smoke run could not fail on damaged sampling**, because the check waits for three bad steps and it has two.
- **Two runs on one machine blocked each other from ever being safe to delete**, and a stopped run could only be deleted
  by skipping every check.
- **Deleting trusted an old receipt**, even when the copy on the Mac was gone. The copies are hashed again first.
- **The package list was empty**: uv environments have no `pip`.

---

## 2026-12-31 — `azr.seed` did nothing, so runs could not be repeated or varied

**Symptom:** none visible; found while preparing seed runs.

**Root cause:** `azr.seed` was never read. Reference and task picks used unseeded `random` and `numpy`. For sampling,
verl 0.4.1's `FSDPVLLMShardingManager` always loads a generator seeded with `1000 + rank` before each generation, so
`rollout.seed` has no effect either.

**Fix:** `utils/seeding.py` derives all of them from (`azr.seed`, step), so a resumed or repeated step draws the same
random numbers. Before, a resume restarted the sampling sequence from the beginning.
Tests: `tests/test_setups_and_seeds.py`. Not yet run on a GPU.

---

## 2026-12-31 — vLLM cascade attention damages proposer text

**Symptom:** text sampled inside training was noisier than text sampled from the same weights by a separate script.

**Root cause:** vLLM 0.8.5 turns cascade attention on by itself when many running prompts share a long prefix, and it
computes wrong results ([vllm#17652](https://github.com/vllm-project/vllm/issues/17652)). Proposer prompts share one.
Solver prompts share too little to trigger it.

**Evidence:** `cascade_check` in [RESULTS.md](RESULTS.md).

**Fix:** `disable_cascade_attn: True` in `configs/azr_ppo_trainer.yaml`, for every script. To override it, use the
plain key without a leading `+`.

**So it cannot go unnoticed again:** every step compares the sampled tokens with the model's own probabilities and
stops the run if they disagree (`utils/health.py`). verl's documentation treats a gap of 0.1 between sampling and
training probabilities as [significant](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html).

---

## 2026-12-22 — Raw outputs were not saved, and one entropy metric is misleading

**Root cause:** this trainer never read `trainer.rollout_data_dir`, so setting it saved nothing. Separately,
`actor/entropy` is overwritten by each task type in turn, so it only shows the last one, a solver task.

**Fix:** `utils/save_outputs.py` saves every output, and training stops if it cannot. Each task type now logs
`<task>/entropy`. `scripts/selfplay/*.sh` therefore need `trainer.rollout_data_dir`; `tools/run_saved.sh` sets it.

---

## 2026-11-19 — `MemoryError` from `ast.parse` stops training near step 181

**Root cause:** deeply nested generated code makes `ast.parse` raise `MemoryError`, which the partial-credit code did
not catch.

**Fix:** catch it, and score 0 if partial credit fails for any reason, with a warning in the log.

Same runs: log-prob micro-batches of 16 and `gpu_memory_utilization=0.65` were lowered to 4 and 0.45 in
`coder0.5b.sh`. Also, `trainer.del_local_ckpt_after_load=True` deletes the checkpoint it resumes from, so a second
crash loses it. `run_saved.sh` turns that off.

Two trainer quirks: `total_training_steps=T` trains T-1 steps, and vLLM 0.8.5 makes verl use `vllm_rollout_spmd.py`,
so a patch to `vllm_rollout.py` does nothing.

---

## 2026-07-26 — Diversity metrics, milestone checkpoints, step-0 eval (mentor's 3 pre-baseline asks)

New file `absolute_zero_reasoner/utils/diversity.py` (6 metrics: `distinct_3`,
`self_bleu_3`, `ast_bigram_entropy`, `tfidf_mean_pairwise_distance`,
`vendi_score_tfidf`, `top_topic_rate`, logged per problem type as
`{problem_type}/diversity/*`), `_save_milestone_checkpoint` in `azr_ray_trainer.py`
(permanent `global_step_N_copy/` every 50 steps, alongside the existing rolling
checkpoint), and `trainer.val_before_train=True` in both launch scripts (step-0
eval, logged at `step=0`). All purely additive — no existing metric/reward/training
code touched.

Reviewed across two rounds of independent fresh-context agents (ML correctness,
production-safety, adversarial) before and after committing, actually executing
code rather than reading it. Bugs found and fixed:

- `ast_bigram_entropy` pooled bigrams globally before normalizing → invariant to
  repetition count, moved backwards on a collapse sweep. Fixed: entropy over
  per-snippet structural fingerprints instead.
- `pytokenize.TokenizeError` doesn't exist (real name `TokenError`) → tokenizer
  fallback was dead code, silently dropped `distinct_3`/`self_bleu_3` on any
  malformed snippet. Fixed: correct exception name.
- `self_bleu` clipped against summed reference counts instead of max-of-single-ref
  → inflated redundancy at realistic batch sizes. Fixed: proper modified-precision
  clipping.
- `vendi_score`/`mean_pairwise_distance` inverted on near-empty snippets (char
  n-gram TF-IDF gives a zero vector under 3 chars, breaking the diagonal-is-1
  assumption). Fixed: filter sub-minimum-length snippets before vectorizing.
- Milestone checkpoint copy wasn't atomic — an interrupted `shutil.copytree`
  (disk-full, network blip, OOM-kill, all with precedent below) left a corrupted
  directory indistinguishable from a valid one. Fixed: copy to `.tmp`, verify
  size/file-count against source, atomic rename only on success.
- A genuine two-process race on the same milestone step (reproduced with two real
  processes): fixed with a unique per-call tmp name, which just moved the race to
  the final `rename()` — fixed again by treating "destination already exists after
  rename fails" as a graceful no-op instead of an error.
- Also fixed: no internal batch-size/token cap (safety depended on
  `train_batch_size` staying small elsewhere) → added `_MAX_SNIPPETS`/
  `_MAX_TOKENS_PER_SNIPPET`; failure logging now includes a full traceback;
  one-time warning if the 50-step milestone interval isn't a multiple of
  `save_freq`.

Not bugs, just worth knowing: `top_topic_rate` is the weakest of the 6 metrics
(correct direction, low sensitivity near its n=16 floor — lean on the other 5).
`trainer.wandb_run_id=null` in both scripts means wandb never actually resumes the
same run on a crash-restart (pre-existing, unrelated to this change) — a crash
mid-baseline will fragment the training curve across multiple wandb runs.

---

## 2026-07-26 — scikit-learn missing on the pod; requirements.txt isn't the real env spec

**Symptom:** first pod launch crashed at import: `ModuleNotFoundError: No module
named 'sklearn'`.

**Root cause:** `diversity.py` claimed scikit-learn was "already in
requirements.txt" — that file is never actually installed anywhere in this
project's setup. The real spec is `azr_env.yml` (RUNPOD_SETUP.md step 3), which had
no scikit-learn at all.

**Fix:** added `scikit-learn==1.7.2` to `azr_env.yml`; corrected `diversity.py`'s
docstrings. (Also hit Gotcha #6 below again fixing this — `pip install` from a
shell without `conda activate azr` landed the package in system Python instead.)

---

## 2026-07-24 — Smoke-test run crashed at step 23/24: RunPod balance depletion, not a bug

**Symptom:** wandb run `v8qakieb` (32-step smoke test) stopped mid-run with no error
in the training log; wandb showed `state: crashed` at step 23.

**Root cause:** RunPod balance ran low and the pod auto-stopped — not a code or
training issue. `global_step_20` checkpoint survived intact (~5.6GB, first real
measured checkpoint size); `global_step_10` is the already-known-corrupted one from
the disk-space incident below.

**Fix:** add funds, redeploy/resume. No code change needed —
`trainer.resume_mode=auto` would have resumed from `global_step_20` if reused; in
practice a fresh sanity-check run under a new experiment name was used instead to
avoid resuming stale smoke-test state into the real baseline.

---

## 2026-07-24 — wandb Api() AttributeError from unactivated conda env

**Symptom:** `AttributeError: module 'wandb' has no attribute 'Api'` when verifying
W&B auth on the pod, right after `~/.bashrc` was fine and the key looked correct.

**Root cause:** the check was run without `conda activate azr` first, so `python`
resolved to base/system Python's minimal (or absent) `wandb` install instead of the
env's real one.

**Fix:** always `source /workspace/miniconda3/etc/profile.d/conda.sh && conda
activate azr` before any Python check on the pod. A bare `python` call silently
uses the wrong interpreter — it doesn't error loudly, it just gives confusing
downstream errors.

---

## 2026-07-24 — Pod GPU unavailable → recovery, and a "fresh" pod that wasn't

**Symptom:** RunPod reported "Your Pod's GPUs are no longer available" for the
original pod. First instinct was to assume total data loss and start over.

**Investigation:** Network Volumes are decoupled from pod/GPU lifecycle — the volume
(`/workspace`: conda env, repo, checkpoints, seed data) persists independently of
whether a pod/GPU is currently attached to it. Checked Storage → Network Volumes
before doing anything destructive.

**What actually happened:** the original volume was still there but in a datacenter
with no available hardware to attach it to. Deploying a new pod auto-created a *new*
volume (`strong_lime_opossum_volume`, 50GB, auto-generated name) rather than reusing
the old one. Resized it to 70GB while still empty (cheaper/safer than resizing a
volume with data on it).

**Follow-up gotcha:** the first `git clone` attempt on the "new" pod failed with
"destination path already exists" — turned out RunPod had rescheduled the *same*
pod onto new hardware (confirmed via matching Jupyter proxy URL prefix), not
provisioned a truly empty one. Diagnosis: conda env at `/workspace/miniconda3` was
fully intact (skip the ~20min rebuild), but `~/.bashrc` was reset to default
(missing `HF_HOME`/`WANDB_API_KEY` exports) — the container's root filesystem is
ephemeral even across a "restart," only `/workspace` (the volume) survives.

**Fix:** re-add the two `export` lines to `~/.bashrc`, `git reset --hard HEAD` to
resync the working tree (see the git-checkout gotcha below), skip the conda rebuild
entirely.

**Unresolved:** the *original* volume (pre-migration) had a corrupted
`global_step_10` checkpoint (see disk-space entry below) that was never confirmed
deleted — the `rm -rf` command dropped mid-execution (`Network is unreachable`).
Moot for now since we're on a different volume, but if that old volume is ever
reattached, check for and delete that directory before resuming from it.

---

## 2026-07-21 — Disk-space exhaustion corrupts a checkpoint save

**Symptom:** `RuntimeError: PytorchStreamWriter failed writing file` /
`unexpected pos X vs Y` while saving the `global_step_10` checkpoint.

**Root cause:** `df -h /workspace` reported the shared cluster-wide MooseFS
capacity (755T/351T avail) — not the actual per-volume quota — which masked the
real problem. Actual volume usage was ~50GB/50GB, including a hidden, un-globbed
`.cache` directory: a 6.2GB orphaned pip cache that `pip cache purge` couldn't
touch because `pip cache dir` pointed elsewhere (`/root/.cache/pip`, outside the
volume) while the actual bloat was under `/workspace/.cache/pip`.

**Fix:** `conda clean --all --yes` (freed ~3GB of genuinely stale package cache,
most of `pkgs/` was legitimately in use) + manually `rm -rf
/workspace/.cache/pip` (freed 6.2GB). ~10GB freed total. Longer-term fix: grow the
volume so this class of failure has more headroom (see RUNBOOK.md — this is why the
current volume is provisioned at 70GB instead of the original 50GB).

**Lesson:** never trust `df -h` inside a RunPod network-volume-backed container for
"how much space do I actually have left" — it reports the underlying cluster
filesystem's total capacity, not the volume's billed quota.

---

## 2026-07-21 — `wandb.login()` rejects a valid 86-char API key

**Symptom:** `ValueError: API key must be 40 characters long, yours was 86` when
calling `wandb.login(key=...)` on the pod, despite the key being valid (confirmed
independently via `wandb.Api()` and a newer local wandb version with `verify=True`).

**Root cause:** `wandb==0.20.1` (what `azr_env.yml` installs) has a hardcoded
`== 40` character check in the *interactive login* codepath (`apikey.write_key`) —
unrelated to whether the key is actually valid. Newer wandb key formats are longer
than 40 chars; this version's login path never accounts for that.

**Fix:** never call `wandb.login()` explicitly on the pod. Export `WANDB_API_KEY`
as an env var and let `wandb.Api()` / `wandb.init()` (what the training script
itself calls) read it directly — that path has no such length check.

**Earlier in the same debugging thread:** the *first* key provided
(36 chars) was simply too short/wrong — a
separate, unrelated issue from the 40-char bug above. Got the correct 86-char key
and re-verified before hitting the login bug.

---

## 2026-07-21 — CUDA OOM after dropping to a single GPU

**Symptom:** `Tried to allocate 16.44 GiB... 14.40 GiB is free` inside
`actor.update_policy → loss.backward()`, on the first real training step after
adapting the stock 2-GPU `coder3b.sh` script for a single GPU.

**Root cause:** the script had `n_gpus_per_node=1` / `tensor_model_parallel_size=1`
/ `ulysses_sequence_parallel_size=1` (all correctly reduced from 2), but the
per-GPU batch-size configs were left at the 2-GPU values
(`ppo_micro_batch_size_per_gpu=16`). Dropping `ulysses_sequence_parallel_size`
from 2→1 removes the sequence-parallel split of each long (~14k-token) training
sequence's backward-pass activations across GPUs — so the same activation memory
that used to be split across 2 GPUs now had to fit on 1, without the batch size
being re-derived to compensate.

**Fix (commit `b48a8d3`):**
- `ppo_micro_batch_size_per_gpu`: 16 → 4
- `log_prob_micro_batch_size_per_gpu` (both `ref` and `rollout`): 64 → 16
- `optimizer_offload`: False → True (moves Adam optimizer state to CPU RAM between
  uses — same math, just relocates *persistent* memory pressure off the GPU;
  independent fix from the micro-batch change above, which addresses *transient*
  activation-memory spikes)

**Self-inflicted follow-up bug:** while making this fix, also added
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (PyTorch's own suggested remedy
for the "reserved but unallocated" fragmentation warning that often accompanies
OOM messages) — without checking vLLM compatibility first. This immediately broke
the next run with `AssertionError: Expandable segments are not compatible with
memory pool` — vLLM's `CuMemAllocator` explicitly asserts against this setting at
startup. Removed it entirely (commit `6d9b826`). **Do not add this env var to any
AZR launch script** — it's specifically incompatible with vLLM, not a generic
"free win" PyTorch flag.

---

## 2026-07-21 (or earlier) — `hf_transfer` missing

**Symptom:** `ValueError: ... 'hf_transfer' package is not available` on the very
first dataset/model download attempt.

**Root cause:** the pod image sets `HF_HUB_ENABLE_HF_TRANSFER=1` by default, but
`hf_transfer` isn't listed in `azr_env.yml`'s dependencies.

**Fix:** `pip install hf_transfer` — one-time, persists on the volume once the
conda env is created there.

---

## 2026-07-21 (or earlier) — `git checkout -- .` silently reverts a push

**Symptom:** a training run on the pod was still using old (pre-fix) batch-size
values, even though `git log` on the pod showed the correct latest commit as HEAD.

**Root cause:** the pod's clone is a normal (non-bare) repo. A `git push` from the
Mac into it only moves the branch pointer — it does **not** touch the pod's working
tree or index. Running `git checkout -- .` afterward restores files *from the
stale index*, which silently re-reverts to the old code even though HEAD is
correct.

**Fix:** always `git reset --hard HEAD` on the pod after a push, never
`git checkout -- .`. Documented as Gotcha #1 in RUNPOD_SETUP.md.

---

## 2026-07-19/20 (planning) — Fork repo 404 / repo restructure

**Symptom:** `Afras99/Absolute-Zero-Reasoner` returned 404 on GitHub despite being
configured as `origin`.

**Fix:** abandoned that repo entirely. Fresh `git clone` of the official
`LeapLabTHU/Absolute-Zero-Reasoner`, new private repo created under Afras99
(`azr-novelty-reward`), `origin` repointed via SSH to the personal GitHub account,
`upstream` set to the official repo, `master` kept as a clean mirror with all work
isolated to `novelty-reward`.

---

## Retracted recommendation — RunPod Spot pricing

Suggested switching to Spot pricing (~60% cheaper) for cost savings, without
verifying feasibility first. **Retracted** after checking: Network Volumes are
Secure-Cloud-only; Spot pods are a Community-Cloud-only feature. Mutually
exclusive — since checkpoint/resume safety entirely depends on volume persistence,
Spot isn't usable for this project as currently architected. No implementation
effort was wasted since this was caught before acting on it.
