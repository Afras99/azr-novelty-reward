# Changelog / Debug Log

Chronological record of real incidents hit while standing up this project, root
causes, and fixes — so we (or a future agent) don't re-debug the same thing twice.
Most recent first. For the current high-level project status see
[RUNBOOK.md](RUNBOOK.md); for the step-by-step pod setup procedure see
[RUNPOD_SETUP.md](RUNPOD_SETUP.md).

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
(`wandb_v1_XesUYdwm8QhcE1NAvi6dv1mf25Y`, 36 chars) was simply too short/wrong — a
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
