"""Runs the patched AZR trainer code with a scripted model instead of a GPU.

  AZR_REPO=/path/to/patched/azr python -m pytest -q tests/test_real_trainer.py

Needs the azr environment and downloads the Qwen tokenizer. Skipped anywhere else.
"""
import gzip
import json
import os
import sys
from types import SimpleNamespace

import pytest

REPO = os.environ.get("AZR_REPO")
if not REPO:
    pytest.skip("AZR_REPO is not set", allow_module_level=True)
sys.path.insert(0, REPO)

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl import DataProto

import absolute_zero_reasoner.trainer.ppo.azr_ray_trainer as T
from absolute_zero_reasoner.rewards.reward_managers import CodeIORewardManager
from absolute_zero_reasoner.utils.code_utils.python_executor import PythonExecutor
from absolute_zero_reasoner.utils.health import HealthCheck
from absolute_zero_reasoner.utils.save_outputs import OutputSaver

R_MAX, P_MAX = 200, 1200
GOOD = ("<think> add one </think> <answer> ```python\ndef f(a):\n    b = a + 1\n    return b\n```\n"
        "```input\n3\n``` </answer>")
BAD = "<think> copy </think> <answer> 120 </answer>"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B")


class Model:
    """Returns fixed text. A None answer runs to the token limit."""
    world_size = 1

    def __init__(self, tok, answers):
        self.tok, self.answers = tok, answers

    def generate_sequences(self, b):
        ids, mask, n = b.batch["input_ids"], b.batch["attention_mask"], len(b)
        resp = torch.full((n, R_MAX), self.tok.pad_token_id)
        rmask = torch.zeros((n, R_MAX), dtype=mask.dtype)
        for i in range(n):
            a = self.answers[i % len(self.answers)]
            t = self.tok.encode("x = 1\n" * R_MAX)[:R_MAX] if a is None else self.tok.encode(a) + [self.tok.eos_token_id]
            resp[i, :len(t)], rmask[i, :len(t)] = torch.tensor(t), 1
        full = torch.cat([mask, rmask], 1)
        return DataProto.from_single_dict({
            "prompts": ids, "responses": resp, "input_ids": torch.cat([ids, resp], 1), "attention_mask": full,
            "position_ids": full.cumsum(1) - 1})

    def compute_log_prob(self, b):
        ent = torch.arange(len(b)).float()[:, None].expand(len(b), R_MAX).clone()
        return DataProto.from_single_dict({"entropys": ent, "old_log_probs": torch.zeros(len(b), R_MAX)})


class Remote:
    """Stands in for the Ray dataset actor."""
    def __getattr__(self, name):
        return SimpleNamespace(remote=lambda *a, **k: (0, 0) if name == "truncate_datasets" else {} if "type" in name else 0)


def test_compute_batch_saves_exact_outputs(tok, tmp_path, monkeypatch):
    with initialize_config_dir(REPO + "/absolute_zero_reasoner/configs", version_base=None):
        cfg = compose("azr_ppo_trainer", ["reward_fn.extraction_type=answer_conditional", "azr.reward.n_samples=2",
                                          "algorithm.adv_estimator=reinforce_plus_plus",
                                          "trainer.balance_batch=True", "trainer.n_gpus_per_node=1"])
    monkeypatch.setattr(T.ray, "get", lambda x: x)
    prompt = "A conversation between User and Assistant.\nUser: write code\nAssistant: <think>"
    # The model continues after the prompt, so its text starts inside <think>.
    answers = [GOOD[len("<think>"):], BAD[len("<think>"):], None, GOOD[len("<think>"):]]
    t = T.CodeIORayPPOTrainer.__new__(T.CodeIORayPPOTrainer)
    t.config, t.tokenizer, t.global_steps, t._past_epoch_window = cfg, tok, 7, 10
    t.use_reference_policy = t.use_critic = t.use_rm = False
    t.actor_rollout_wg, t.dataset_manager = Model(tok, answers), Remote()
    t.reward_fn = CodeIORewardManager(
        tokenizer=tok, num_examine=0, split="train", reward_fn_extraction_type="answer_conditional",
        math_metric="math_verify", splitter=cfg.reward_fn.splitter, output_path=str(tmp_path),
        generation_reward_config=cfg.azr.reward.generation_reward_config, max_prompt_length=6144)
    t.output_saver = OutputSaver(tmp_path / "outputs", tok)
    t.reward_fn.output_saver = t.output_saver
    t.health = HealthCheck(tmp_path, limit=1e9)  # the scripted model has made-up probabilities

    enc = tok.encode(prompt)
    ids = torch.full((4, P_MAX), tok.pad_token_id)
    mask = torch.zeros((4, P_MAX), dtype=torch.long)
    ids[:, -len(enc):], mask[:, -len(enc):] = torch.tensor(enc), 1
    info = {"chosen_references": [{"snippet": "def f(a):\n    return a", "original_snippet": "def f(a):\n    return a",
                                   "imports": []}], "composite_functions": np.array([])}
    obj = lambda x: np.array([x] * 4 + [None], dtype=object)[:4]
    batch = DataProto.from_single_dict({
        "input_ids": ids, "attention_mask": mask, "position_ids": mask.cumsum(1) - 1,
        "reward_model": obj({"ground_truth": "", "style": "rule"}), "data_source": obj("gen_code_i"),
        "extra_info": obj(info), "problem": obj("")})
    executor = PythonExecutor(timeout_length=5, ast_check=True, max_workers=1)
    out, metrics = t._compute_batch(batch, {}, {}, problem_type="gen_code_i", executor=executor)

    files = {p.name.split(".")[1]: p for p in (tmp_path / "outputs").glob("*.gz")}
    rows = [json.loads(x) for x in gzip.open(files["gen_code_i"], "rt")]
    assert len(rows) == 4 and {r["step"] for r in rows} == {7}
    for i, r in enumerate(rows):  # what is on disk is what the trainer trains on
        n = int(out.batch["response_mask"][i].sum())
        assert r["response_ids"] == out.batch["responses"][i][:n].tolist()
        assert r["reward"] == pytest.approx(out.batch["token_level_scores"][i].sum().item())
        assert r["prompt"] == prompt
        assert r["uid"] == out.non_tensor_batch["uid"][i]
        assert r["entropy"] == pytest.approx(i)
    assert sorted(r["hit_limit"] for r in rows) == [False, False, False, True]
    assert any("<|endoftext|>" in r["response"] for r in rows)  # special tokens are kept
    good = [r["reward"] for r in rows if "b = a + 1" in r["response"]]
    bad = [r["reward"] for r in rows if " 120 " in r["response"]]
    assert min(good) > max(bad)
    assert metrics["gen_code_i/entropy"] == metrics["actor/entropy"]
    assert "gen_code_i/sampling_gap" in metrics and "gen_code_i/sampling_gap_all" in metrics
    # The two valid programs were each tried twice by the solver, and those tries are saved too.
    assert sum(1 for _ in gzip.open(files["gen_code_i_difficulty"], "rt")) == 4


def test_validation_outputs_are_saved(tok, tmp_path):
    t = T.CodeIORayPPOTrainer.__new__(T.CodeIORayPPOTrainer)
    t.config = OmegaConf.create({"reward_model": {"enable": False}, "trainer": {"log_val_generations": 0}})
    t.tokenizer, t.global_steps, t._executor = tok, 10, None
    t.actor_rollout_wg, t.output_saver = Model(tok, [GOOD, None]), OutputSaver(tmp_path, tok)
    t.val_reward_fn = lambda b, **k: (torch.eye(len(b), R_MAX), {"accuracy": 0.5}, None, None)
    ids = torch.ones((2, 5), dtype=torch.long)
    t.val_dataloader = [{"input_ids": ids, "attention_mask": ids, "position_ids": ids,
                         "data_source": np.array(["cruxeval_i"] * 2, dtype=object)}]
    assert t._validate()["val/test_score/cruxeval_i"] == 1.0
    rows = [json.loads(x) for x in gzip.open(next(tmp_path.glob("step00010.val.*")), "rt")]
    assert [r["hit_limit"] for r in rows] == [False, True] and rows[0]["reward"] == 1.0


def test_refuses_to_run_without_a_folder(tok):
    with pytest.raises(ValueError, match="raw outputs would be lost"):
        OutputSaver(None, tok)


def test_same_step_twice_keeps_both(tok, tmp_path):
    s = OutputSaver(tmp_path, tok)
    m = Model(tok, [BAD])
    ids = torch.ones((1, 5), dtype=torch.long)
    b = m.generate_sequences(DataProto.from_single_dict({"input_ids": ids, "attention_mask": ids}))
    s.save("val", 1, b)
    s.save("val", 1, b)
    assert len(list(tmp_path.glob("*.gz"))) == 2
    s.metrics(1, {"x": np.float64(2.5), "y": torch.tensor(3)})
    assert json.loads((tmp_path / "metrics.jsonl").read_text())["x"] == 2.5


def test_pool_file_is_whole_and_verl_loads_what_resume_picks(tmp_path, monkeypatch):
    """The real pool writer, real torch files and verl's own search for the newest checkpoint."""
    import pickle
    import sys
    from types import SimpleNamespace as NS

    from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
    sys.path.insert(0, REPO + "/tools")
    import azrdata
    home = tmp_path / "checkpoints/x"
    t = T.CodeIORayPPOTrainer.__new__(T.CodeIORayPPOTrainer)
    t.dataset_manager = NS(get_all_data_with_type_counters=NS(remote=lambda: {"input": [1]}))
    monkeypatch.setattr(T.ray, "get", lambda x: x)
    t._save_datasets(home / "datasets")
    assert pickle.load(open(home / "datasets/datasets.pkl", "rb")) == {"input": [1]}
    assert [p.name for p in (home / "datasets").iterdir()] == ["datasets.pkl"]
    for s in (10, 20):
        (home / f"global_step_{s}/actor").mkdir(parents=True)
        for x in ("model", "optim", "extra_state"):
            torch.save({"w": torch.ones(1000)}, home / f"global_step_{s}/actor/{x}_world_size_1_rank_0.pt")
        torch.save({}, home / f"global_step_{s}/data.pt")
    f = home / "global_step_20/actor/optim_world_size_1_rank_0.pt"
    f.write_bytes(f.read_bytes()[:-30])
    (home / "latest_checkpointed_iteration.txt").write_text("20")
    assert azrdata.resume(NS(run_dir=str(tmp_path))) == 0
    assert find_latest_ckpt_path(str(home)).endswith("global_step_10")


def test_launch_script_settings_exist_in_the_config():
    import re
    text = open(REPO + "/scripts/selfplay/coder0.5b.sh").read()
    body = text[text.index("main_azr_ppo"):].replace("\\\n", " ")
    args = [a.replace("'", "") for a in body.split() if re.match(r"\+?[a-z_]+\.[\w.]+=", a) and "$" not in a]
    assert len(args) > 80
    with initialize_config_dir(REPO + "/absolute_zero_reasoner/configs", version_base=None):
        cfg = compose("azr_ppo_trainer", args)
    # Two are kept, because verl deletes the oldest before it writes the next one.
    assert cfg.trainer.max_actor_ckpt_to_keep == 2 and not cfg.trainer.remove_previous_ckpt_in_save
