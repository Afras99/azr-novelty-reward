# AZR Novelty-Reward — Runbook

Project: reproduce AZR self-play at small scale, then add an embedding-based novelty
reward to the proposer and sweep λ. Diversity is the intervention, transfer (held-out
benchmark gains) is the metric.

**Model choice (revised after step-economics analysis, 21 Jul 2026):** 0.5B is the
primary model for the full baseline + λ sweep, not just the smoke test. Reasoning:
splitting the mentor's 50–100 A100-hr envelope across 4 arms gives ~115–235 steps/arm
at 0.5B vs only ~40–85 steps/arm at 1.5B (measured: ~384s/step at 0.5B, extrapolated
~1000–1150s/step at 1.5B on a single GPU with no tensor parallelism to amortize the
larger model's memory-bandwidth cost). Too few steps at 1.5B to see a real trained
signal. 1.5B is reserved for a single confirmation run on the best-performing λ, only
if budget remains after the 0.5B sweep.

Branch layout: `master` mirrors official LeapLabTHU repo; all our work lives on `novelty-reward`.

## Phase 0 — Local (no GPU) ✅ / in progress

- [x] Private mirror on GitHub (`Afras99/azr-novelty-reward`), `upstream` = official repo
- [x] `scripts/selfplay/coder0.5b.sh` — single-GPU smoke-test config (Qwen2.5-Coder-0.5B)
- [x] `scripts/selfplay/coder1.5b.sh` — single-GPU baseline config (Qwen2.5-Coder-1.5B)
- [x] Proposer task-distribution instrumentation (log proposed tasks + diversity metrics
  to W&B) — implemented in `absolute_zero_reasoner/utils/diversity.py`, 6 metrics across
  lexical/structural/semantic-proxy axes, logged per problem type under
  `{problem_type}/diversity/*`. Built, adversarially reviewed (3 independent agents
  caught 4 real bugs pre-launch), and regression-tested at production batch size — see
  CHANGELOG.md 2026-07-26 entry for the full bug list and fixes. Not yet verified on an
  actual pod run (only tested standalone against synthetic data so far).
- [ ] Novelty reward (`novelty_reward` config block + embedding distance vs replay buffer)

Note: training cannot run on the Mac (CUDA/flash-attn/vLLM are Linux+NVIDIA only).
Local work = code + config only; every run happens on the pod.

## Phase 1 — RunPod smoke test ✅ (0.5B pipeline validated end-to-end, 21–24 Jul 2026)

See [RUNPOD_SETUP.md](RUNPOD_SETUP.md) for the exact connect/setup/launch commands,
current gotchas, and pod ops. See [CHANGELOG.md](CHANGELOG.md) for the full incident
history (OOM fixes, wandb bugs, disk-space corruption, GPU-unavailable recovery) —
this section is the high-level status only.

Network volume: **70GB** (grown from an auto-created 50GB after the original pod's
GPU hardware became unavailable and a new pod was deployed — see CHANGELOG.md
"Pod GPU unavailable → recovery"). Originally grown from 50GB→75GB target on the
*first* volume after a checkpoint-save failure caused by running out of space; the
current volume is a different one (`strong_lime_opossum_volume`, resized to 70GB)
since the original pod's hardware was reclaimed by RunPod.

`actor_rollout_ref.rollout.gpu_memory_utilization` raised 0.4 → 0.65 in both scripts
(0.5B/1.5B leave most of an 80GB card idle at 0.4). **Confirmed safe end-to-end** as
of the live run below — this was the main open risk (eval codepath + offloaded
optimizer + raised vLLM memory utilization, all three together, had never been
exercised in the same step) and it passed cleanly at step 10 (checkpoint save +
validation both completed, real `val/test_score/*` numbers logged, run continued to
step 11+ without error).

**Current live run (24 Jul 2026):** wandb run `v8qakieb`
(`research_07/azr`, exp name `azr_coder0.5b_baseline`), `total_epochs=1` (32-step
smoke run), started 2026-07-24T12:01:17Z, ~370–420s/step (matches the ~384s/step
estimate used for the budget table below). Monitored via the wandb API from the Mac
(`.venv` + `WANDB_API_KEY`) rather than pasting pod logs back and forth.

## Phase 2 — 0.5B baseline (λ=0)

```bash
bash scripts/selfplay/coder0.5b.sh trainer.total_epochs=<N>
```
- This IS the control run. Intrinsic rewards all disabled = pure learnability proposer.
- Diversity instrumentation is now merged (see Phase 0 checklist above) — the collapse
  of the task distribution over training is Figure 1 of the paper. Still needs one real
  pod run to confirm the metrics behave sensibly on live proposer output (only tested
  against synthetic snippets so far) before trusting this baseline's Figure 1 data.
- **Pick an explicit step target, don't default to `total_epochs=30`** (a leftover
  from the 3B/paper script that would blow the entire budget on one arm). One
  `epoch` in this dataloader = 32 steps; target ~150–200 steps/arm as a starting
  point (`total_epochs≈5–6`), revise once real reward-curve data comes in.

## Phase 3 — λ sweep

Same script + novelty overrides, e.g.:
```bash
bash scripts/selfplay/coder0.5b.sh \
  azr.reward.generation_reward_config.novelty_reward.enabled=True \
  azr.reward.generation_reward_config.novelty_reward.coef=0.25 \
  azr.reward.generation_reward_config.novelty_reward.max=0.5 \
  trainer.experiment_name='azr_coder0.5b_novelty_l025'
```
Arms: λ ∈ {0 (done in Phase 2), 0.25, 0.5}; optional 4th arm: authors' disabled
`mean_edit_distance_reward` as a surface-novelty baseline. Same step count as Phase 2
for a fair comparison across arms.

## Phase 3b — 1.5B confirmation (optional, stretch goal)

Only if budget remains after Phase 3: rerun the best-performing λ from Phase 3 at
1.5B (`coder1.5b.sh`) for the same step count, to check the effect holds at larger
scale. Not required for the core result.

## Phase 4 — Evaluation

- In-distribution: CruxEval / LiveCodeBench-Execution (wired into self-play validation).
- Held-out: HumanEval+/MBPP+ via `evaluation/code_eval`, math via `evaluation/math_eval`.
- Headline number: (held-out gain) vs (in-distribution gain) gap, per λ.

## Budget (mentor envelope: $100–200, A100 80GB ~$1.4–1.5/hr, 0.5B ≈ 384s/step measured)

| Item | Steps/arm | Hours | ~Cost |
|---|---|---|---|
| Smoke test (0.5B) | done | ~1 (incl. debugging) | ~$5 |
| 0.5B baseline λ=0 | ~175 | ~19 | ~$27 |
| λ=0.25, λ=0.5 runs (2 arms) | ~175 each | ~37 | ~$54 |
| Optional surface-novelty arm | ~175 | ~19 | ~$27 |
| Evals + margin/reruns | — | ~10 | ~$15 |
| 1.5B confirmation (Phase 3b, optional) | ~175 | ~48 | ~$70 |
| **Total (4 arms + evals, no 1.5B)** | | **~85** | **~$123** |
| **Total (+ 1.5B confirmation)** | | **~133** | **~$193** |

Step time assumes the `gpu_memory_utilization=0.65` bump holds up — if it delivers a
real speedup, revise these down. Numbers will firm up once Phase 2 actually runs.

## Ops rules

- Checkpoints + seed data live on the network volume, never on the pod's ephemeral disk.
- `trainer.resume_mode=auto` is on — a killed pod resumes from the last checkpoint.
- Never commit secrets (.env, W&B keys, PATs). `.env` is gitignored.
- Push `novelty-reward` after every working change; the pod is disposable, the branch is not.
