# AZR Novelty-Reward — Runbook

> **Old plan, July 2026.** The novelty-reward sweep below was not run from here. Current runs are in
> [EXPERIMENTS.md](EXPERIMENTS.md) and GPU steps in [VAST.md](VAST.md). Commands below that call
> `scripts/selfplay/*.sh` directly now stop, because raw outputs would not be saved.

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

Branch layout then: `master` mirrored the official LeapLabTHU repo; all our work lived on `novelty-reward`.

## Phase 0 — Local (no GPU) ✅ / in progress

- [x] Mirror on GitHub (private then, public now) (`Afras99/azr-novelty-reward`), `upstream` = official repo
- [x] `scripts/selfplay/coder0.5b.sh` — single-GPU smoke-test config (Qwen2.5-Coder-0.5B)
- [x] `scripts/selfplay/coder1.5b.sh` — single-GPU baseline config (Qwen2.5-Coder-1.5B)
- [x] Proposer task-distribution instrumentation — 6 diversity metrics in
  `absolute_zero_reasoner/utils/diversity.py`, logged per problem type as
  `{problem_type}/diversity/*`. See CHANGELOG.md 2026-07-26 for the bug list/fixes.
  Not yet verified on a real pod run (standalone-tested only so far).
- [ ] Novelty reward (`novelty_reward` config block + embedding distance vs replay buffer)

Note: training cannot run on the Mac (CUDA/flash-attn/vLLM are Linux+NVIDIA only).
Local work = code + config only; every run happens on the pod.

## Phase 1 — RunPod smoke test ✅ (0.5B pipeline validated end-to-end, 21–24 Jul 2026)

See [RUNPOD_SETUP.md](RUNPOD_SETUP.md) for the exact connect/setup/launch commands,
current gotchas, and pod ops. See [CHANGELOG.md](CHANGELOG.md) for the full incident
history (OOM fixes, wandb bugs, disk-space corruption, GPU-unavailable recovery) —
this section is the high-level status only.

Network volume: **70GB**, `strong_lime_opossum_volume` (replaced the original 50GB
`azr` volume after that pod's GPU hardware became unavailable — see CHANGELOG.md
"Pod GPU unavailable → recovery").

`gpu_memory_utilization` raised 0.4 → 0.65 in both scripts — **confirmed safe
end-to-end**, passed cleanly at step 10 (checkpoint save + validation both
completed, real `val/test_score/*` logged).

**Smoke-test history:** run `v8qakieb` (32-step target) crashed at step 23/24 —
RunPod balance depletion, not a code issue (CHANGELOG.md 2026-07-24). Real
checkpoint size confirmed: `global_step_20` ≈ 5.6GB (`global_step_10` is a known
corrupted 979K from the earlier disk-space incident). A follow-up sanity-check run
(`azr_sanitycheck`, 3 steps, fresh experiment name to avoid resuming stale state)
is verifying the diversity/milestone/step-0-eval changes on a real pod before the
full 200-step baseline. Monitored via the wandb API from the Mac.

## Phase 2 — 0.5B baseline (λ=0)

```bash
bash scripts/selfplay/coder0.5b.sh trainer.total_epochs=<N>
```
- This IS the control run. Intrinsic rewards all disabled = pure learnability proposer.
- Diversity instrumentation merged (Phase 0) — this run's collapse curve is Figure 1.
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
| Smoke test (0.5B) | done | several (crash + restart, see CHANGELOG) | more than the original ~$5 estimate |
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
