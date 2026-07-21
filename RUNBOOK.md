# AZR Novelty-Reward — Runbook

Project: reproduce AZR self-play at small scale (0.5B smoke → 1.5B baseline), then add an
embedding-based novelty reward to the proposer and sweep λ. Diversity is the intervention,
transfer (held-out benchmark gains) is the metric.

Branch layout: `master` mirrors official LeapLabTHU repo; all our work lives on `novelty-reward`.

## Phase 0 — Local (no GPU) ✅ / in progress

- [x] Private mirror on GitHub (`Afras99/azr-novelty-reward`), `upstream` = official repo
- [x] `scripts/selfplay/coder0.5b.sh` — single-GPU smoke-test config (Qwen2.5-Coder-0.5B)
- [x] `scripts/selfplay/coder1.5b.sh` — single-GPU baseline config (Qwen2.5-Coder-1.5B)
- [ ] Proposer task-distribution instrumentation (log proposed tasks + diversity metrics to W&B)
- [ ] Novelty reward (`novelty_reward` config block + embedding distance vs replay buffer)

Note: training cannot run on the Mac (CUDA/flash-attn/vLLM are Linux+NVIDIA only).
Local work = code + config only; every run happens on the pod.

## Phase 1 — RunPod smoke test (~$5, do this before adding full credit)

See [RUNPOD_SETUP.md](RUNPOD_SETUP.md) for the exact connect/setup/launch
commands and known gotchas — this section is the high-level plan only.

1. RunPod → Secure Cloud → **1× A100 80GB** pod, template "RunPod PyTorch", with a
   **network volume** (50–100 GB) mounted at `/workspace` (checkpoints must survive pod stop).
2. On the pod:
   ```bash
   cd /workspace
   git clone https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git azr && cd azr
   # then overlay our branch (private repo; push from laptop or use a GitHub PAT):
   git remote add mine https://<PAT>@github.com/Afras99/azr-novelty-reward.git
   git fetch mine novelty-reward && git checkout novelty-reward
   conda env create -f azr_env.yml && conda activate azr
   pip install -r flashattn_requirements.txt
   python -m absolute_zero_reasoner.data_construction.process_code_reasoning_data
   wandb login   # use your W&B API key
   ```
3. Smoke run (0.5B, a few self-play iterations):
   ```bash
   bash scripts/selfplay/coder0.5b.sh trainer.total_epochs=1
   ```
   Success = self-play loop iterates, W&B logs appear, checkpoint written under `/workspace`.
   Watch GPU memory (`nvidia-smi`) — if far below 80GB, raise
   `actor_rollout_ref.rollout.gpu_memory_utilization` later for speed.
4. Stop the pod when done. Only after this passes, add the remaining credit.

## Phase 2 — 1.5B baseline (λ=0)

```bash
bash scripts/selfplay/coder1.5b.sh
```
- This IS the control run. Intrinsic rewards all disabled = pure learnability proposer.
- The instrumentation (Phase 0) must be merged first — the collapse of the task
  distribution over training is Figure 1 of the paper.

## Phase 3 — λ sweep

Same script + novelty overrides, e.g.:
```bash
bash scripts/selfplay/coder1.5b.sh \
  azr.reward.generation_reward_config.novelty_reward.enabled=True \
  azr.reward.generation_reward_config.novelty_reward.coef=0.25 \
  azr.reward.generation_reward_config.novelty_reward.max=0.5 \
  trainer.experiment_name='azr_coder1.5b_novelty_l025'
```
Arms: λ ∈ {0 (done in Phase 2), 0.25, 0.5}; optional 4th arm: authors' disabled
`mean_edit_distance_reward` as a surface-novelty baseline.

## Phase 4 — Evaluation

- In-distribution: CruxEval / LiveCodeBench-Execution (wired into self-play validation).
- Held-out: HumanEval+/MBPP+ via `evaluation/code_eval`, math via `evaluation/math_eval`.
- Headline number: (held-out gain) vs (in-distribution gain) gap, per λ.

## Budget (mentor envelope: $100–200, A100 80GB ~$1.6–1.9/hr)

| Item | Hours | ~Cost |
|---|---|---|
| Smoke test (0.5B) | 2–3 | $5 |
| 1.5B baseline λ=0 | 15–20 | $30–38 |
| λ=0.25, λ=0.5 runs | 30–40 | $55–75 |
| Evals + margin/reruns | 10–15 | $20–30 |
| **Total** | **~60–80** | **~$110–150** |

## Ops rules

- Checkpoints + seed data live on the network volume, never on the pod's ephemeral disk.
- `trainer.resume_mode=auto` is on — a killed pod resumes from the last checkpoint.
- Never commit secrets (.env, W&B keys, PATs). `.env` is gitignored.
- Push `novelty-reward` after every working change; the pod is disposable, the branch is not.
