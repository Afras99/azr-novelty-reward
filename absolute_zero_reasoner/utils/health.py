"""Stop a run whose sampled text does not come from the model being trained.

The sampling gap is how much less likely the sampled tokens are than the model itself expects:
mean(-log p(token) - entropy), in nats per token. For text really sampled from the model at temperature 1 it is
about 0 whatever the model has learned, so it needs no baseline. In the 31 Dec 2026 check it was at most 0.04 when
sampling was healthy and about 0.7 for damaged tasks. It also moves if vLLM samples from other weights.
"""
import math
from pathlib import Path

LIMIT, PATIENCE, FIRST = 0.25, 3, 50


def sampling_gap(log_probs, entropy, mask, first=None):
    mask = mask.float()
    if first:
        mask = mask * (mask.cumsum(-1) <= first)
    return (((-log_probs - entropy) * mask).sum() / mask.sum().clamp(min=1)).item()


class SamplingDamaged(RuntimeError):
    pass


class HealthCheck:
    def __init__(self, out_dir, limit=LIMIT, patience=PATIENCE):
        self.stop_file = Path(out_dir) / "HEALTH_STOP"
        self.limit, self.patience, self.bad = limit, patience, {}

    def update(self, step, kind, gap, whole=0.0):
        if not abs(whole) <= self.limit:  # only a warning: long texts were not part of the 31 Dec check
            print(f"AZR_HEALTH step {step} {kind}: sampling gap over all tokens {whole:.3f}", flush=True)
        ok = math.isfinite(gap) and abs(gap) <= self.limit
        self.bad[kind] = 0 if ok else self.bad.get(kind, 0) + 1
        if not ok:
            print(f"AZR_HEALTH step {step} {kind}: sampling gap {gap:.3f}, limit {self.limit}", flush=True)
        if self.bad[kind] >= self.patience:
            why = f"step {step}: {kind} sampling gap {gap:.3f} for {self.patience} steps in a row, healthy is near 0"
            self.stop_file.write_text(why + "\n")  # run_saved.sh sees this and does not retry
            raise SamplingDamaged(why)
