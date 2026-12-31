"""Make azr.seed control every random choice this code makes, step by step.

Before this, azr.seed was never read, the reference picks were unseeded, and verl's FSDP + vLLM path always
sampled from a generator seeded with 1000 + rank, whatever rollout.seed said.

Everything is reseeded from (seed, step), so a step rerun from a checkpoint draws the same random numbers as
the first time. Outputs can still differ a little: GPU kernels and executor timeouts are not exact.
"""
import random

import numpy as np
from omegaconf import open_dict


def _derive(*parts):
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])


def seed_driver(config):
    """Data order and anything random before the first step."""
    with open_dict(config):
        config.data.seed = int(config.azr.seed)
    seed_step(config.azr.seed, 0)


def seed_step(seed, step):
    """Reference and task picks for one step. Call at the start of every step."""
    random.seed(_derive(seed, step, 1))
    np.random.seed(_derive(seed, step, 2))


class StepSeeded:
    """Wraps the rollout workers so that each generation call carries its own sampling seed."""

    def __init__(self, workers, seed, current_step):
        self._workers, self._seed, self._current_step = workers, seed, current_step
        self._step, self._call = None, 0

    def __getattr__(self, name):
        return getattr(self._workers, name)

    def generate_sequences(self, prompts):
        step = self._current_step()
        self._call = self._call + 1 if step == self._step else 0
        self._step = step
        prompts.meta_info["azr_sampling_seed"] = _derive(self._seed, step, 3, self._call)
        return self._workers.generate_sequences(prompts)


def seeded_rollout_worker(cls):
    """The verl worker, sampling from the seed that StepSeeded put on the batch."""
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.utils.device import get_torch_device

    class SeededWorker(cls):
        @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
        def generate_sequences(self, prompts):
            manager = self.rollout_sharding_manager
            if getattr(manager, "gen_random_states", None) is None:
                raise RuntimeError("verl changed how it seeds sampling, so azr.seed would be ignored")
            seed = _derive(prompts.meta_info.pop("azr_sampling_seed"), manager.device_mesh["dp"].get_local_rank())
            device = get_torch_device()
            before = device.get_rng_state()
            device.manual_seed(seed)
            manager.gen_random_states = device.get_rng_state()  # verl loads this just before vLLM samples
            device.set_rng_state(before)
            return super().generate_sequences(prompts)

    SeededWorker.__name__ = SeededWorker.__qualname__ = cls.__name__
    return SeededWorker
