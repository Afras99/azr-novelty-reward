#!/bin/bash
# Train on the pod with everything saved in one folder: /workspace/runs/$RUN
#
#   RUN=fix_s2 SETUP=fix SEED=2 STEPS=200 bash tools/run_saved.sh [extra trainer settings]
#
# SETUP is baseline, fix or whole_response. RUN needs an entry in EXPERIMENTS.md, committed before the run.
# Run it inside tmux, from the AZR repo, with the azr env active. Give the same RUN again to resume.
# Set HF_REPO=<user>/<repo> to also upload to a private Hugging Face dataset. Leave it out to copy to the Mac only.
set -uo pipefail
: "${RUN:?set RUN to a new name for this run}" "${STEPS:?set STEPS}"
: "${SETUP:?set SETUP to baseline, fix or whole_response}" "${SEED:?set SEED, for example 1}"
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-/workspace/runs}; VOLUME=${VOLUME:-/workspace}; DIR=$RUNS/$RUN
SCRIPT=${SCRIPT:-scripts/selfplay/coder0.5b.sh}

grep -q "output_saver.save(problem_type" absolute_zero_reasoner/trainer/ppo/azr_ray_trainer.py 2>/dev/null || {
  echo "STOP: raw outputs would not be saved. This code version has no output saver."; exit 1; }
git diff --quiet HEAD -- || {
  echo "STOP: this checkout has uncommitted changes, so the run could not be repeated. Commit them first."; exit 1; }
case $RUN in smoke_*) ;; *) grep -qxF "### $RUN" EXPERIMENTS.md 2>/dev/null || {
  echo "STOP: EXPERIMENTS.md has no '### $RUN' entry. Write down what this run is for first."; exit 1; } ;; esac
G=azr.reward.generation_reward_config
case $SETUP in
  baseline)       ARMS=($G.copy_warning=False $G.partial_credit=False $G.check_region=answer) ;;
  fix)            ARMS=($G.copy_warning=True  $G.partial_credit=True  $G.check_region=answer) ;;
  whole_response) ARMS=($G.copy_warning=True  $G.partial_credit=True  $G.check_region=response) ;;
  *) echo "STOP: SETUP must be baseline, fix or whole_response, not $SETUP"; exit 1 ;;
esac
[ -n "${WANDB_API_KEY:-}" ] || ARMS+=("trainer.logger=['console']")

# A short run of the same setup and commit has to have finished with nothing missing, on this machine.
SMOKE=$RUNS/smoke_${SETUP}_$(git rev-parse --short=8 HEAD)
if [ "$STEPS" -ge 50 ] && [ -z "${SKIP_SMOKE:-}" ]; then
  python "$HERE/azrdata.py" passed "$SMOKE" || {
    echo "STOP: run the short test first: tools/vast.py smoke <ID> --setup $SETUP"; exit 1; }
fi

latest() { find "$DIR/checkpoints" -name latest_checkpointed_iteration.txt -exec cat {} + 2>/dev/null | sort -n | tail -1; }
if [ -f "$DIR/expected.json" ]; then
  # Resuming under the same name with another setup or seed would mix two experiments.
  python - "$DIR/expected.json" "$SETUP" "$SEED" <<'P' || exit 1
import json, sys
old = json.load(open(sys.argv[1]))
if (old["setup"], str(old["seed"])) != (sys.argv[2], sys.argv[3]):
    sys.exit(f"STOP: this RUN was started as {old['setup']} seed {old['seed']}. Use a new RUN name.")
P
fi
if [ -z "$(latest)" ]; then
  # Training rewrites these files in place, so a second run here would otherwise start from the first run's pool.
  for f in seed_io code_f_seed_io; do cp "data/3b_coder_$f.jsonl" "data/0.5b_coder_$f.jsonl" || exit 1; done
fi
mkdir -p "$DIR/logs" "$DIR/wandb"
export WANDB_DIR=$DIR/wandb
python "$HERE/azrdata.py" start "$DIR" --repo . --steps "$STEPS" --setup "$SETUP" --seed "$SEED" \
  --command "$SCRIPT ${ARMS[*]} azr.seed=$SEED $*" || exit 1

if [ -n "${HF_REPO:-}" ]; then
  # Prove that uploading works before paying for training.
  python "$HERE/azrdata.py" push "$DIR" --hf "$HF_REPO" || { echo "STOP: upload to $HF_REPO does not work"; exit 1; }
  python "$HERE/azrdata.py" push "$DIR" --hf "$HF_REPO" --every 1800 >> "$DIR/logs/push.log" 2>&1 &
  PUSH=$!; trap 'kill $PUSH 2>/dev/null' EXIT
fi

for attempt in 1 2 3 4 5 6; do
  [ "$(latest || true)" = "$STEPS" ] && break
  if [ -f "$DIR/outputs/HEALTH_STOP" ]; then
    echo "STOPPED ON PURPOSE: $(cat "$DIR/outputs/HEALTH_STOP")" | tee -a "$DIR/logs/supervisor.log"; break
  fi
  LOG=$DIR/logs/train.$(date -u +%Y%m%dT%H%M%S).log
  # Continue the same W&B run after a crash.
  ID=$(cat "$DIR"/logs/*.log 2>/dev/null | grep -o 'runs/[a-z0-9]\{8\}' | tail -1 | cut -d/ -f2)
  echo "attempt $attempt from step $(latest || true), log $LOG" | tee -a "$DIR/logs/supervisor.log"
  # del_local_ckpt_after_load=True deletes the checkpoint it resumes from, so a second crash would lose it.
  # Training runs model-written code, so it does not get the upload token.
  env -u HF_TOKEN bash "$SCRIPT" trainer.experiment_name="$RUN" trainer.total_training_steps="$STEPS" \
    trainer.default_local_dir="$DIR/checkpoints" trainer.rollout_data_dir="$DIR/outputs" \
    trainer.del_local_ckpt_after_load=False hydra.run.dir="$DIR/hydra" ${ID:+trainer.wandb_run_id=$ID} \
    azr.seed="$SEED" "${ARMS[@]}" "$@" 2>&1 | tee -a "$LOG"
  echo "attempt $attempt exited with code ${PIPESTATUS[0]}" | tee -a "$DIR/logs/supervisor.log"
  sleep "${RETRY_WAIT:-20}"
done

[ -n "${PUSH:-}" ] && { kill "$PUSH" 2>/dev/null; wait "$PUSH" 2>/dev/null; }
mkdir -p "$DIR/seeds_end" && cp data/0.5b_coder_*seed_io.jsonl "$DIR/seeds_end/" 2>/dev/null
python "$HERE/azrdata.py" seal "$DIR" --volume "$VOLUME"; SEALED=$?
if [ -n "${HF_REPO:-}" ]; then python "$HERE/azrdata.py" push "$DIR" --hf "$HF_REPO" || SEALED=1; fi
echo
echo "DO NOT DELETE this machine yet. On the Mac, run:"
echo "  python3 tools/vast.py receive <INSTANCE_ID> $RUN --checkpoints${HF_REPO:+ --hf $HF_REPO}"
echo "Delete only when it prints SAFE TO DELETE."
exit $SEALED
