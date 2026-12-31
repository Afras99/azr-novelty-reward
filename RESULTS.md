# Results

One entry per finished run in [EXPERIMENTS.md](EXPERIMENTS.md): the answer, the numbers, where they came from, and
what they do not show.

### cascade_check

31 December 2026. **Cascade attention damages proposer text in training, and turning it off fixes it.**

Excess surprise over the first 50 tokens, in nats per token: how much less likely the sampled tokens are than the
model itself expects. Healthy sampling is near 0. 64 outputs per task type, same step-10 checkpoint.

| Sampling | code_i | code_o | code_f |
|---|---|---|---|
| Training loop, cascade off | -0.003 | 0.037 | 0.018 |
| Training loop, cascade on | 0.674 | 0.775 | 0.018 |
| Separate script, small batches | 0.050 | -0.055 | 0.134 |

Also measured with the settings now in `coder0.5b.sh`:

- Peak GPU memory 74,401 of 81,920 MiB. A step where all 384 outputs ran to 8,096 tokens did not run out.
- About 5.8 minutes a step. Saving, reloading and exporting a checkpoint worked.

Not shown: any effect on what a full run learns. That needs the reruns. Longer prompts late in a run are untested.
