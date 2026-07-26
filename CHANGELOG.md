# Changelog / Debug Log

Chronological record of real incidents hit while standing up this project, root
causes, and fixes — so we (or a future agent) don't re-debug the same thing twice.
Most recent first. For the current high-level project status see
[RUNBOOK.md](RUNBOOK.md); for the step-by-step pod setup procedure see
[RUNPOD_SETUP.md](RUNPOD_SETUP.md).

---

## 2026-07-26 — Proposer task-diversity instrumentation built, 4 bugs caught pre-launch

**What:** implemented the proposer task-distribution instrumentation from the RUNBOOK
Phase 0 checklist — mentor's "Figure 1" ask, needed before the real 200-step baseline
launch (see RUNBOOK.md Phase 1/2). New file
`absolute_zero_reasoner/utils/diversity.py`, wired into `azr_ray_trainer.py` right next
to the existing `num_valid_programs` logging so it flows through the same
`logger.log()` call — new W&B metric groups `{gen_code_i,gen_code_o,gen_code_e,gen_code_f}/diversity/*`,
7 fields each (`n_evaluated` + 6 metrics: `distinct_3`, `self_bleu_3`,
`ast_bigram_entropy`, `tfidf_mean_pairwise_distance`, `vendi_score_tfidf`,
`top_topic_rate`). Purely additive/read-only — new namespaced keys only, no existing
metric, reward, or training-dynamics code touched.

**Process note:** before this went anywhere near the pod, three independent review
agents (fresh context, no knowledge of each other or of the implementation reasoning)
were run against the finished module from different angles — ML/math correctness,
production-safety, and adversarial bug-hunting. All three actually executed code
against the module rather than just reading it. This caught 4 real bugs that had
already passed my own initial testing:

- **`ast_bigram_entropy` gave a backwards signal.** Pooling all AST bigrams across the
  batch into one Counter before normalizing means Shannon entropy is invariant to
  uniformly rescaling counts — duplicating a snippet any number of times left the value
  completely unchanged, and it actually *rose* on a simulated collapse sweep. Fixed by
  computing entropy over the distribution of per-snippet structural fingerprints
  instead (exact duplicates now correctly collapse to one fingerprint, dropping entropy).
- **Tokenizer fallback was dead code.** `pytokenize.TokenizeError` doesn't exist (real
  name is `tokenize.TokenError`) — every tokenizer failure raised a fresh
  `AttributeError` instead of falling back to `.split()`, silently dropping `distinct_3`
  and `self_bleu_3` for the whole batch on any malformed/truncated snippet (a plausible
  real occurrence with LLM-generated code cut off at a token limit).
- **`self_bleu` clipped against the sum of all references instead of the max of any
  single one** (the correct modified-precision definition) — inflated apparent
  redundancy for ordinary shared syntax at realistic batch sizes.
- **`vendi_score`/`mean_pairwise_distance` inverted on near-empty snippets** — char
  3-5gram TF-IDF gives an all-zero vector for anything under 3 characters, and
  `cosine_similarity` of a zero vector against itself is 0 not 1, breaking the
  diagonal-is-1 assumption both metrics depend on. A proposer degenerating into
  near-empty garbage would have read as *maximally diverse* instead of degenerate.

All 4 fixed and covered by targeted regression tests proving the specific failure mode
is gone (not just "it runs"), plus the original directional sanity checks re-verified
at the real production batch size (`data.train_batch_size=64`). A 5th, lower-severity
finding (no internal cap, so worst-case cost depended on `train_batch_size` staying
small) was also fixed with an internal `_MAX_SNIPPETS`/`_MAX_TOKENS_PER_SNIPPET` cap so
the module's safety doesn't depend on an invariant living in a different file.

**Lesson:** independent adversarial review — fresh context, actually running code
rather than reading it, different angles per reviewer — caught bugs across all three
angles that one person's own testing had missed. Worth doing before any new
metric/reward code touches a real multi-hour paid training run, not just this one.

---

## 2026-07-26 — Milestone checkpoints + step-0 eval (remaining mentor pre-baseline asks)

**What:** the other two items from the mentor's pre-baseline checklist (diversity
instrumentation, previous entry, was #1).

- **Milestone checkpoints** (`_save_milestone_checkpoint` in `azr_ray_trainer.py`,
  called from `_save_checkpoint`): every 50 steps, copies the checkpoint into a
  permanent `global_step_N_copy/` directory on the same network volume (`_copy` suffix
  convention already present in `absolute_zero_reasoner/utils/convert2hf.py`).
  Deliberately does NOT touch `remove_previous_ckpt_in_save` (stays `True`, still needed
  for `resume_mode=auto` crash recovery) — this is a separate, additive mechanism.
  Never auto-deletes a milestone (plan is to manually archive all of them to local
  storage once a run finishes); instead tracks the real cumulative size of milestone
  copies and warns past a conservative 25GB estimate — deliberately not via
  `shutil.disk_usage`/`df`, which the 2026-07-21 disk-space entry below already
  documents as unreliable on this network-volume setup.

- **Step-0 eval**: `trainer.val_before_train` was explicitly `False` in both
  `coder0.5b.sh` and `coder1.5b.sh` (overriding the trainer's own default of `True`).
  Flipped both to `True` so `_validate()` runs once against the held-out set before any
  training step, logged at `step=0` — the base-model number to measure all later gains
  against.

**Process note — same 3-angle independent review as the diversity instrumentation,
this time on the milestone-checkpoint code and the `val_before_train` flip:**

- **Correctness reviewer** confirmed the directory-naming/timing logic is sound (no
  off-by-one between `self.global_steps` and the checkpoint directory verl actually
  creates), but flagged — and a second, independent **adversarial reviewer actually
  reproduced with a real disk-full test** (a 5MB HFS+ volume via `hdiutil`) — a real bug:
  `shutil.copytree` is not atomic, and the original code's `dst.exists()` check couldn't
  tell a complete copy from a partial/corrupted one. An interrupted copy (disk-full,
  network blip, OOM-kill — all three have precedent in this project's own history, see
  entries below) left a corrupted directory that looked like a valid milestone forever
  after, discoverable only when someone tried to load it, possibly much later. The same
  adversarial pass also found a subtler variant with no exception at all: a source file
  rewritten mid-copy produced a silently torn destination file logged as a clean
  "success."
  - **Fixed**: copy to a `.tmp` name, verify the copy's total size/file-count exactly
    matches the source, and only then atomically rename to the final `_copy` name. A
    failure now leaves nothing at the final name (obviously missing, safe to notice and
    retry) instead of a silently corrupt one. Verified with a regression suite that
    reproduces the exact failure modes found (simulated mid-copy `OSError`, a torn/
    truncated file) and confirms no artifact survives at the final name either way, plus
    re-confirms the original no-op/idempotency/multi-milestone-accumulation behavior
    still holds.
  - Also fixed on the same pass: exception logging now includes a full traceback (was
    just `str(e)`); a one-time warning if `interval=50` isn't a multiple of
    `trainer.save_freq` (previously milestones could silently never fire with no
    indication at all if that config relationship ever broke); and a boundary
    off-by-one in the headroom-warning comparison (`>` → `>=`).

- A third reviewer verified the `val_before_train` flip specifically for the
  crash-resume scenario, since that's this project's realistic failure mode (see
  CHANGELOG history below): confirmed `self.global_steps` is restored from the
  checkpoint *before* the `val_before_train` gate is checked, so the step-0 eval
  correctly does not re-fire (and can't waste GPU-hours or corrupt wandb history) on a
  resumed run. No bug found in this specific change. It did surface one unrelated,
  pre-existing issue worth knowing: both scripts hardcode `trainer.wandb_run_id=null`,
  so wandb mints a brand-new run on every crash-resume rather than continuing the same
  one — out of scope for this change, not something introduced here, but it means a
  crash mid-baseline would fragment the training curve across multiple wandb runs.

---

## 2026-07-26 — Second independent review round (post-commit) on the same 3 changes

**What:** after committing the diversity instrumentation + milestone checkpoints +
step-0 eval (previous two entries), ran a SECOND round of fully independent review —
2 more fresh-context agents (correctness, adversarial), no memory of the first round's
findings, given only the committed diff (`ed0a9f3`) and told to verify everything by
executing code, not trust the commit message. Goal: confirm the previous fixes
actually hold under real conditions, not just in the fixer's own tests.

**Result: no new critical bugs.** Both the atomic-rename guarantee and the resume-safety
of `val_before_train` were re-confirmed under genuinely real conditions this round (a
real `hdiutil`-backed disk-full test, a real injected `rename()` failure, a real
two-OS-process concurrent race) — all held up as claimed.

Two new, smaller findings led to two more fixes:

- **A genuine two-process race on the same milestone step**, reproduced with two real
  processes hitting `global_step_200` simultaneously: with the (at-the-time) fixed
  `.tmp` name, one process's in-flight copy got `rmtree`'d out from under it by the
  other's cleanup, and both attempts failed (cleanly — no corruption, but a missed
  milestone logged only as an easy-to-miss warning). **Fixed** by making the temp name
  unique per call (`.tmp.{pid}.{uuid}`) — but a follow-up test then found this only
  moved the race, not removed it: both processes can still independently complete their
  own copy and both reach the final `rename()`, where the loser fails because POSIX
  rename can't replace an already-populated directory (still safe — one copy always
  lands — but surfaces as a confusing "failure" on the losing side). **Fixed again** by
  catching that specific rename failure and checking whether `dst` now exists — if so,
  another attempt already won this milestone in the meantime, so clean up and log an
  info-level no-op instead of propagating an error. Re-tested with the same
  two-real-process race: both processes now return cleanly, one via an actual save, one
  via the graceful no-op.
- **`top_topic_rate` is a noticeably weaker discriminator than the other 5 metrics**,
  especially near its own documented n=16 floor — confirmed correct in direction across
  every trial, just less sensitive. Since this metric runs on the filtered
  `valid_programs` subset per problem type (not the full `train_batch_size=64`), real
  per-call `n` may often land under that floor in practice. Not a bug (the floor's
  "can't tell yet" behavior is intentional), just an expectation to set: treat this as
  the weakest of the six signals, lean on the other five.
- Also fixed on this pass: the diversity-metrics failure log at the trainer call site
  now includes a full traceback (was `str(e)` only, inconsistent with the
  milestone-checkpoint code's logging).

**Lesson:** a second, independent review round on already-fixed code — with reviewers
that had zero knowledge of what the first round found — caught a real regression in the
FIX itself (the unique-tmp-name change eliminating one race while silently leaving a
narrower one), not just new issues in the original code. Fixing a bug found by adversarial
review doesn't mean the fix itself doesn't need the same scrutiny.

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
