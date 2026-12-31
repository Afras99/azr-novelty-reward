# Experiments

One entry per run, written **before** it starts. `tools/run_saved.sh` refuses a run whose name is not here.
Results go in [RESULTS.md](RESULTS.md). Runs from before 31 December 2026 are recorded in the private
`azr-experiment-data` folder.

## To add a run

Copy this, with the run name in the heading. Status is `proposed`, `approved`, `running`, `done` or `failed`.

```
 ### fix_s4
 - Question: what this run answers, and what each outcome would mean
 - Setup: fix, seed 4, 200 steps
 - Commit: the pushed commit it runs from
 - Command: python3 tools/vast.py train <ID> fix_s4 --setup fix --seed 4 --steps 200
 - Status: proposed
 - Data: where the saved run is
 - Cost: machine, hours, dollars
```

## Rerun plan (proposed, no run approved or started)

Question: with sampling fixed and one code version, does each setup behave the same way across seeds?

Order: the three `baseline` seeds first, then `fix`, then `whole_response`. Stop and read the results after each
group. A seed gives every setup the same random numbers, but the task pools differ after step 1, so the same numbers
then pick different references. Only the starting point is matched: compare groups of seeds, not pairs.

- `fix` and `whole_response` differ only in what the check reads, so that pair isolates it. That one switch has two
  effects, both kept as in the original run: code written without `<answer>` tags still gets the failing reward but can
  enter the task pool, and a valid answer followed by a stray `</think>` fails.
- "200 steps" is 199 updates: the trainer stops when its counter reaches the total. It is the same for every run.
- `fix` and `baseline` differ in two things, the prompt warning and partial credit, so a difference between them
  belongs to the combination.
- About 20 hours and $19 per run at $0.94/h, from the measured 5.8 minutes a step. Nine runs are about $170, plus
  a short test per setup and machine.

Measures, decided in advance and computed from the saved raw outputs:

1. Share of proposer outputs that pass, scoring **every** run with both check regions, by the same offline script.
2. New distinct programs that are nontrivial and solved by some but not all solver attempts (`*_difficulty` files).
3. Share of outputs at the token limit, and entropy, per task type.
4. CRUXEval and LiveCodeBench-Execution scores every 10 steps.

Report every seed, not only the mean: three runs are too few for a mean alone to be convincing.
The offline script for 1 and 2 is not written yet. It needs only the saved files, so it cannot force a rerun.

### baseline_s1
- Question: does the proposer still stop writing code when sampling is not damaged?
- Setup: baseline, seed 1, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> baseline_s1 --setup baseline --seed 1 --steps 200
- Status: proposed
- Data: none yet

### baseline_s2
- Question: does baseline_s1 repeat with seed 2?
- Setup: baseline, seed 2, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> baseline_s2 --setup baseline --seed 2 --steps 200
- Status: proposed
- Data: none yet

### baseline_s3
- Question: does baseline_s1 repeat with seed 3?
- Setup: baseline, seed 3, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> baseline_s3 --setup baseline --seed 3 --steps 200
- Status: proposed
- Data: none yet

### fix_s1
- Question: do the warning and partial credit together keep the proposer writing checkable code?
- Setup: fix, seed 1, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> fix_s1 --setup fix --seed 1 --steps 200
- Status: proposed
- Data: none yet

### fix_s2
- Question: does fix_s1 repeat with seed 2?
- Setup: fix, seed 2, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> fix_s2 --setup fix --seed 2 --steps 200
- Status: proposed
- Data: none yet

### fix_s3
- Question: does fix_s1 repeat with seed 3?
- Setup: fix, seed 3, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> fix_s3 --setup fix --seed 3 --steps 200
- Status: proposed
- Data: none yet

### whole_response_s1
- Question: does reading the whole response change what the proposer writes, or only what is counted?
- Setup: whole_response, seed 1, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> whole_response_s1 --setup whole_response --seed 1 --steps 200
- Status: proposed
- Data: none yet

### whole_response_s2
- Question: does whole_response_s1 repeat with seed 2?
- Setup: whole_response, seed 2, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> whole_response_s2 --setup whole_response --seed 2 --steps 200
- Status: proposed
- Data: none yet

### whole_response_s3
- Question: does whole_response_s1 repeat with seed 3?
- Setup: whole_response, seed 3, 200 steps
- Commit: to be set when approved
- Command: python3 tools/vast.py train <ID> whole_response_s3 --setup whole_response --seed 3 --steps 200
- Status: proposed
- Data: none yet

## Checks

### cascade_check
- Question: does vLLM's cascade attention damage proposer text in the real training loop?
- Setup: fix, seed control not in place yet; 10 steps, then step 11 twice from the same checkpoint, cascade off and on
- Commit: bbf37ae plus the MemoryError fix and a hook that saved raw outputs
- Command: one-off script, kept with the project files as `azr-vast-check/azr_check.py`
- Status: done
- Data: `azr_check_results.tar.gz` on Afras's Mac: raw outputs, logs, settings. The step 10 checkpoint was not kept
- Cost: Vast.ai A100 80GB
