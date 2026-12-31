# RunPod connect + setup — reference for agents

> **Old.** Runs now use Vast.ai, see [VAST.md](VAST.md). The volume named below was deleted. The repo is now public,
> so a machine can clone it directly. Memory settings below are superseded by `scripts/selfplay/coder0.5b.sh`.
> Start runs with `tools/run_saved.sh`. The gotchas at the bottom still apply.

This is the battle-tested path for standing up this repo on a fresh RunPod pod and
launching a self-play run. Written after debugging several real failures (see
Gotchas at the bottom) — follow this as-is rather than re-deriving it.

Repo was **private** then; it is public now. The pod cannot `git clone` it directly. Instead: clone the
public upstream AZR repo on the pod, then push our branch into it from the
developer's machine over SSH. See "Getting the code onto the pod" below.

## 0. Prerequisites (already done once, don't repeat)

- Personal GitHub SSH key at `~/.ssh/id_ed25519_personal`, added to RunPod
  (Settings → SSH Public Keys) and to GitHub (Afras99 account).
- A RunPod **Network Volume** (70GB, `strong_lime_opossum_volume`, ID
  `ugfs4lyysq`, datacenter `CA-MTL-3`) — location is fixed at creation, all
  future pods must deploy in that same datacenter. (Replaced the original 50GB
  `azr` volume — see CHANGELOG.md "Pod GPU unavailable → recovery".)
- `.env` in the repo root with `WANDB_API_KEY=...` (gitignored, never commit it).

## 1. Deploy a pod

RunPod dashboard → Pods → Deploy → same datacenter (`CA-MTL-3`) as the
`strong_lime_opossum_volume` → GPU: A100 PCIe or SXM 80GB (whichever has
availability; PCIe/SXM performance difference is ~10%, not worth waiting on) →
attach the `strong_lime_opossum_volume` network volume, mount path `/workspace`
→ template: RunPod PyTorch (any recent CUDA 12.x) →
**enable SSH terminal access**, disable Jupyter → On-Demand (not Spot, for
reliability during setup) → Deploy.

Get the SSH command from the pod's **Connect** tab, "SSH over exposed TCP" row
(NOT the `ssh.runpod.io` proxy row — that one doesn't support scp). It looks like:
```
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519
```
Replace the key path with the actual personal key:
```bash
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519_personal
```

**IP and port are different every time the pod is redeployed or restarted.**
Always re-check the Connect tab after any stop/restart — don't reuse a stale
IP/port from a previous session.

## 2. Getting the code onto the pod

Two terminals needed throughout this whole setup:
- **Tab A = the developer's Mac** — has the private repo checked out.
- **Tab B = SSH'd into the pod.**

**Tab B (pod):**
```bash
cd /workspace
git clone https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git azr
cd azr
git config receive.denyCurrentBranch ignore
```

**Tab A (Mac), from the repo root:**
```bash
GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal -p <PORT>" \
  git push ssh://root@<POD_IP>/workspace/azr novelty-reward
```

**Tab B (pod) — sync the working tree to what was just pushed:**
```bash
cd /workspace/azr
git reset --hard HEAD
git log --oneline -1   # sanity check: should match the Mac's latest commit
```

⚠️ Do **not** use `git checkout -- .` here — see Gotcha #1 below, it does the
opposite of what you want.

**Tab A (Mac) — copy the secrets file** (has to happen every time the code is
re-pushed to a *new* pod, since `.env` never goes through git):
```bash
# Never copy the whole .env: it now also holds the Vast.ai key.
grep '^WANDB_API_KEY=' ~/personal_projects/azr-novelty-reward/.env | \
  ssh -p <PORT> -i ~/.ssh/id_ed25519_personal root@<POD_IP> 'cat > /workspace/azr/.env'
```
(`scp` uses capital `-P`; `ssh` uses lowercase `-p` — easy to typo.)

## 3. Environment setup (only needed once per network volume — skip if `/workspace/miniconda3` already exists)

**Tab B (pod):**
```bash
cd /workspace
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
bash miniconda.sh -b -p /workspace/miniconda3
source /workspace/miniconda3/etc/profile.d/conda.sh

cd /workspace/azr
conda env create -f azr_env.yml      # ~15-25 min, ~15GB, this is normal
conda activate azr
pip install -r flashattn_requirements.txt   # compiles flash-attn, ~5-15 min
pip install hf_transfer                      # required, see Gotcha #2

mkdir -p /workspace/hf_cache
echo "export HF_HOME=/workspace/hf_cache" >> ~/.bashrc
echo 'export WANDB_API_KEY='$(grep WANDB_API_KEY /workspace/azr/.env | cut -d= -f2) >> ~/.bashrc
source ~/.bashrc

python -m absolute_zero_reasoner.data_construction.process_code_reasoning_data
```

Verify W&B auth without hitting the netrc-length bug (Gotcha #3):
```bash
python -c "import wandb; api = wandb.Api(); print('OK:', api.default_entity)"
```

## 4. Launch a run

Always inside `tmux` — a dropped SSH connection must not kill training.

```bash
tmux new -s smoke
```
Wait for the new prompt to settle (tmux swaps what's listening for keystrokes —
don't paste more until you see it), **then** paste the launch block:
```bash
source /workspace/miniconda3/etc/profile.d/conda.sh && conda activate azr
export HF_HOME=/workspace/hf_cache
cd /workspace/azr
bash scripts/selfplay/coder0.5b.sh trainer.total_epochs=1 2>&1 | tee smoke_test.log
```
(Swap `coder0.5b.sh` for `coder1.5b.sh` for the real baseline run.)

Reattach after a disconnect: `tmux attach -t smoke`. Detach without killing:
`Ctrl-b` then `d`.

**Every new tmux session is a fresh shell** — if `WANDB_API_KEY` isn't in
`~/.bashrc` yet (step 3 above), re-export it before launching or training will
crash with `UsageError: api_key not configured (no-tty)`.

## 5. Monitor

Second SSH connection (don't type into the training pane):
```bash
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519_personal
watch -n 5 nvidia-smi
```
Plus the W&B run URL, printed near the top of the training log
(`wandb: 🚀 View run at https://wandb.ai/research_07/azr/runs/...`).

## 6. Shut down

**Stop the pod whenever not actively training** — the network volume keeps
everything (`conda` env, repo, checkpoints, seed data) so the next session
skips straight to step 1/2/4, no rebuild. Only the GPU-hour billing stops;
the ~$3.50/month volume rent continues regardless.

---

## Gotchas hit in practice (read before repeating a debugging session)

1. **`git checkout -- .` is not `git reset --hard HEAD`.** A `git push` into a
   non-bare repo (which is what the pod's clone is) only moves the branch
   pointer — it updates neither the working tree nor the git index. Running
   `git checkout -- .` afterward restores files *from the stale index*,
   silently reverting to the old code even though `git log` correctly shows
   the new commit as HEAD. Always use `git reset --hard HEAD` after a push to
   the pod.

2. **`hf_transfer` isn't in `azr_env.yml`** but the pod image sets
   `HF_HUB_ENABLE_HF_TRANSFER=1`, so the very first dataset/model download
   fails with `ValueError: ... 'hf_transfer' package is not available`.
   `pip install hf_transfer` fixes it permanently.

3. **`wandb.login(key=...)` can reject a valid key.** This project's W&B key
   is 86 chars (a newer key format); `wandb==0.20.1` (what `azr_env.yml`
   installs) has a hardcoded `== 40` character check in the *interactive
   login* codepath (`apikey.write_key`), and throws `ValueError: API key
   must be 40 characters long`. The fix is to **never call `wandb.login()`
   explicitly** — just export `WANDB_API_KEY` and let `wandb.Api()` /
   `wandb.init()` (what the training script itself calls) read it from the
   environment, which has no such length check.

4. **Single-GPU batch sizes must be re-derived, not just have parallelism
   flags flipped.** The stock `coder3b.sh` assumes 2 GPUs, and
   `ulysses_sequence_parallel_size=2` was splitting each long
   (~14k-token) training sequence's backward-pass activations across both
   GPUs. Dropping to `n_gpus_per_node=1` / `tensor_model_parallel_size=1` /
   `ulysses_sequence_parallel_size=1` removes that split — but the
   `ppo_micro_batch_size_per_gpu` and `log_prob_micro_batch_size_per_gpu`
   values were left at the 2-GPU numbers, causing a CUDA OOM in
   `actor.update_policy → loss.backward()`. Fix (already applied in this
   repo's `coder0.5b.sh` / `coder1.5b.sh`): `ppo_micro_batch_size_per_gpu=4`,
   `log_prob_micro_batch_size_per_gpu=16` (both `ref` and `rollout`),
   `optimizer_offload=True`.

5. **Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` with
   vLLM.** It looks like the standard PyTorch fix for the "reserved but
   unallocated" fragmentation warning in an OOM message, but vLLM's
   `CuMemAllocator` explicitly asserts against it at startup:
   `AssertionError: Expandable segments are not compatible with memory
   pool.` Don't add this env var to any AZR launch script.

6. **A fresh `tmux new -s smoke` is a fresh shell.** It does not inherit
   `export`s from a previous tmux session or SSH connection — only what's in
   `~/.bashrc` (or re-exported manually) survives. `HF_HOME` and
   `WANDB_API_KEY` are both now appended to `~/.bashrc` in step 3 above so
   this stops recurring.

7. **Volume ≠ pod.** `/workspace` is the network volume; everything outside
   it (system packages, anything not explicitly under `/workspace`) is wiped
   on pod stop/restart. Conda, the repo, and HF/checkpoint caches are all
   deliberately placed under `/workspace` for this reason.
