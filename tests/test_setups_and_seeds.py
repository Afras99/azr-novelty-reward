"""The three setups and azr.seed, against the real training code. Needs the azr packages; skipped without them."""
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("verl")
import numpy as np
import torch
from omegaconf import OmegaConf

from absolute_zero_reasoner.data_construction.prompts import get_code_problem_generator_prompt
from absolute_zero_reasoner.rewards.reward_managers import _graduated_gen_reward
from absolute_zero_reasoner.utils.health import LIMIT, HealthCheck, SamplingDamaged, sampling_gap
from absolute_zero_reasoner.utils.seeding import StepSeeded, seed_driver, seed_step, seeded_rollout_worker

CODE = "```python\ndef f(a):\n    return a + 1\n```\n```input\n3\n```"
INSIDE = f"<think> x </think> <answer> {CODE} </answer>"
AFTER = f"<think> x </think> <answer> 4 </answer> {CODE}"


@pytest.mark.parametrize("kind", ["code_i", "code_o"])
def test_warning_is_only_in_the_prompt_when_asked(kind):
    args = dict(problem_type=kind, reference_snippets=[], banned_keywords=["os"], banned_assertion_keywords=[],
                composite_functions=[])
    on, off = (get_code_problem_generator_prompt(**args, copy_warning=x) for x in (True, False))
    assert "CRITICAL WARNING" in on and "CRITICAL WARNING" not in off and "COPY_WARNING" not in on + off
    assert on.replace(on[on.index("### CRITICAL"):on.index("### Evaluation")], "") == off


def test_check_region_decides_if_code_after_the_tag_counts():
    assert _graduated_gen_reward(AFTER) == 0
    assert _graduated_gen_reward(AFTER, check_region="response") == _graduated_gen_reward(INSIDE) > 0.8


def test_deeply_nested_code_does_not_crash():
    _graduated_gen_reward("<think>x</think><answer>```python\nx = " + "-" * 7000 + "1\n```</answer>")


@pytest.mark.parametrize("code", ["x = " + "-" * 7000 + "1", "x = 1\0"])
def test_odd_code_is_rejected_by_the_checker(code):
    from absolute_zero_reasoner.utils.code_utils.python_executor import PythonExecutor
    ok, _ = PythonExecutor(timeout_length=5, ast_check=True, max_workers=1).check_all(
        code="def f(a):\n    " + code + "\n    return a", inputs="1", banned_keywords=["os"], check_determinism=True, imports=[])
    assert not ok


def picks(seed, step):
    seed_step(seed, step)
    return random.random(), np.random.random()


def test_picks_depend_only_on_seed_and_step():
    first = picks(1, 5)
    picks(1, 6)
    assert picks(1, 5) == first != picks(1, 6) and first != picks(2, 5)


def test_azr_seed_sets_data_order():
    cfg = OmegaConf.create({"azr": {"seed": 7}, "data": {}})
    OmegaConf.set_struct(cfg, True)
    seed_driver(cfg)
    assert cfg.data.seed == 7


class Batch:
    def __init__(self):
        self.meta_info = {}


@pytest.fixture
def sample(monkeypatch):
    """Runs generation calls through the real wrapper and worker, and returns the numbers each call would draw."""
    import verl.utils.device as d
    monkeypatch.setattr(d, "get_torch_device", lambda: torch.random)
    monkeypatch.setattr(torch.random, "set_rng_state", torch.set_rng_state, raising=False)

    class Worker:
        rollout_sharding_manager = SimpleNamespace(device_mesh={"dp": SimpleNamespace(get_local_rank=lambda: 0)},
                                                   gen_random_states=torch.get_rng_state())

        def generate_sequences(self, prompts):
            g = torch.Generator()
            g.set_state(self.rollout_sharding_manager.gen_random_states)
            return torch.rand(3, generator=g).tolist()

    def run(seed, steps):
        now = {}
        wg = StepSeeded(seeded_rollout_worker(Worker)(), seed, lambda: now["step"])
        out = []
        for now["step"] in steps:
            out.append(wg.generate_sequences(Batch()))
        return out
    return run


def test_sampling_repeats_from_any_step_and_differs_by_seed(sample):
    before = torch.get_rng_state()
    full = sample(1, [1, 1, 2, 2, 3])
    assert sample(1, [2, 2, 3]) == full[2:]  # a resume at step 2 draws what the first pass drew
    assert len({tuple(x) for x in full}) == 5
    assert not {tuple(x) for x in sample(2, [1, 1, 2, 2, 3])} & {tuple(x) for x in full}
    assert torch.equal(before, torch.get_rng_state())  # training randomness is untouched


def test_worker_keeps_verl_dispatch_and_refuses_an_unknown_verl():
    from verl.single_controller.base.decorator import MAGIC_ATTR

    class Worker:
        rollout_sharding_manager = SimpleNamespace(gen_random_states=None)
    w = seeded_rollout_worker(Worker)
    assert hasattr(w.generate_sequences, MAGIC_ATTR)
    with pytest.raises(RuntimeError, match="azr.seed would be ignored"):
        w().generate_sequences(Batch())


def sampled(damage, temperature=1.0):
    """64 outputs of 80 tokens from a random model, a share of them replaced by random tokens."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 80, 200, generator=g) * 3
    logp = logits.log_softmax(-1)
    tokens = torch.multinomial((logits / temperature).softmax(-1).view(-1, 200), 1, generator=g).view(64, 80)
    bad = torch.rand(64, 80, generator=g) < damage
    tokens = torch.where(bad, torch.randint(200, (64, 80), generator=g), tokens)
    return logp.gather(-1, tokens[..., None])[..., 0], -(logp.exp() * logp).sum(-1), torch.ones(64, 80)


def test_gap_is_zero_for_honest_sampling_and_large_for_damage():
    assert abs(sampling_gap(*sampled(0))) < 0.05
    assert abs(sampling_gap(*sampled(0), first=50)) < 0.05
    assert sampling_gap(*sampled(0.2), first=50) > LIMIT


def test_health_stops_after_three_bad_steps_in_a_row(tmp_path):
    h = HealthCheck(tmp_path)
    for step, gap in enumerate([0.7, 0.7, 0.0, 0.7, float("nan")]):
        h.update(step, "gen_code_i", gap)
        h.update(step, "gen_code_o", 0.01)
    assert not h.stop_file.exists()
    with pytest.raises(SamplingDamaged):
        h.update(5, "gen_code_i", 0.7)
    assert "gen_code_i" in h.stop_file.read_text()
