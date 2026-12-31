"""Rules that have already cost a run or could leak a key. No GPU, no network."""
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def test_safe_training_settings():
    cfg = yaml.safe_load((ROOT / "absolute_zero_reasoner/configs/azr_ppo_trainer.yaml").read_text())
    assert cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["disable_cascade_attn"] is True
    text = (ROOT / "scripts/selfplay/coder0.5b.sh").read_text()
    assert "gpu_memory_utilization=0.45" in text and text.count("log_prob_micro_batch_size_per_gpu=4") == 2


def test_no_keys_in_tracked_files():
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, stdout=subprocess.PIPE,
                           universal_newlines=True).stdout.splitlines()
    key = re.compile(r"wandb_v1_\w{20}|\bhf_[A-Za-z0-9]{30}|\bgh[pousr]_[A-Za-z0-9]{30}|github_pat_\w{30}|-----BEGIN [A-Z ]*PRIVATE KEY")
    bad = []
    for n in names:
        p = ROOT / n
        assert not p.name.startswith(".env") or p.name == ".env.example", n
        if p.is_file() and p.stat().st_size < 2_000_000 and key.search(p.read_text(errors="ignore")):
            bad.append(n)
    assert not bad


def test_env_example_is_shared_and_empty_but_env_is_ignored():
    ignored = lambda n: subprocess.run(["git", "check-ignore", "-q", "--no-index", n], cwd=ROOT).returncode == 0
    assert ignored(".env") and ignored(".env.local") and not ignored(".env.example")
    lines = [x for x in (ROOT / ".env.example").read_text().splitlines() if x and not x.startswith("#")]
    assert lines == ["VAST_API_KEY=", "HF_TOKEN="]


def test_every_run_has_the_required_fields_and_a_result():
    runs = re.split(r"^### ", (ROOT / "EXPERIMENTS.md").read_text(), flags=re.M)[1:]
    results = (ROOT / "RESULTS.md").read_text()
    for r in runs:
        name = r.split("\n")[0]
        for field in ("Question", "Setup", "Commit", "Command", "Status", "Data"):
            assert f"- {field}:" in r, f"{name} has no {field}"
        if "- Status: done" in r:
            assert f"### {name}\n" in results, f"{name} is done but RESULTS.md has no entry"


def test_pod_requirements_come_from_the_env_file():
    from pod_setup import requirements
    req = requirements((ROOT / "azr_env.yml").read_text())
    assert "vllm==0.8.5" in req and "verl==0.4.1" in req and not any("flash" in r for r in req)
