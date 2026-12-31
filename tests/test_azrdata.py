"""python3 -m pytest -q tests   (no GPU, no network, about 20 seconds)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUN = "demo"


def sh(cmd, cwd=None, **env):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **env},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A 100-step run that crashes at step 57 and resumes, made through run_saved.sh."""
    vol, bin_dir = tmp_path_factory.mktemp("vol"), tmp_path_factory.mktemp("bin")
    repo = vol / "azr"
    trainer = repo / "absolute_zero_reasoner/trainer/ppo/azr_ray_trainer.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_text("old code\n")
    (repo / "data").mkdir()
    for f in ("seed_io", "code_f_seed_io"):
        (repo / f"data/3b_coder_{f}.jsonl").write_text("start\n")
        (repo / f"data/0.5b_coder_{f}.jsonl").write_text("left by an earlier run\n")
    (repo / ".env").write_text("WANDB_API_KEY=secret")
    (repo / ".gitignore").write_text(".env\ndata/0.5b_*\n")
    sh(["git", "init", "-q"], repo)
    sh(["git", "add", "-A"], repo)
    sh(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], repo)
    env = dict(RUN=RUN, STEPS="100", SETUP="fix", SEED="2", RUNS=str(vol / "runs"), VOLUME=str(vol), CRASH_AT="57", RETRY_WAIT="0",
               SCRIPT=str(ROOT / "tests/fake_train.sh"), PATH=str(bin_dir) + ":" + os.environ["PATH"])
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_dir / "python").chmod(0o755)
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 1 and "raw outputs would not be saved" in out  # refuses without the patch
    trainer.write_text("self.output_saver.save(problem_type, ...)\n")
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 1 and "uncommitted changes" in out
    commit = lambda: sh(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "x"], repo)
    commit()
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 1 and "EXPERIMENTS.md has no" in out  # refuses a run nobody wrote down
    (repo / "EXPERIMENTS.md").write_text(f"### {RUN}\n")
    sh(["git", "add", "-A"], repo)
    commit()
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **{**env, "SETUP": "typo"})
    assert code == 1 and "SETUP must be" in out
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 1 and "run the short test first" in out
    head = sh(["git", "rev-parse", "--short=8", "HEAD"], repo)[1].strip()
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **{**env, "RUN": f"smoke_fix_{head}", "STEPS": "3"})
    assert code == 0, out
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 0, out
    assert "attempt 2 from step 50" in out
    return vol


@pytest.fixture
def world(finished, tmp_path):
    """A private copy of the finished run and of this repo, so tests can damage them."""
    vol = tmp_path / "vol"
    shutil.copytree(finished, vol)
    home = tmp_path / "home"
    shutil.copytree(ROOT / "tools", home / "tools")
    (home / "runs").mkdir()

    def cmd(name, *extra):
        args = [name, RUN]
        if name == "receive":
            args += ["--from", vol / "runs" / RUN, "--volume", vol]
        return sh([sys.executable, home / "tools/azrdata.py", *args, *extra])
    cmd.run, cmd.store, cmd.home = vol / "runs" / RUN, home / "store" / RUN, home
    return cmd


def test_complete_run_is_safe_and_listed(world):
    code, out = world("receive", "--checkpoints")
    assert code == 0 and "SAFE TO DELETE" in out, out
    assert "safe to delete" in (world.home / "INDEX.md").read_text()
    names = json.loads((world.store / "MANIFEST.json").read_text())["files"]
    assert any("global_step_50_copy" in n for n in names)
    assert not any("global_step_100/" in n for n in names)  # rolling twin of global_step_100_copy
    assert not any(".env" in n for n in names)


def test_setup_and_seed_reach_the_trainer_and_the_record(finished):
    run = finished / "runs" / RUN
    exp = json.loads((run / "expected.json").read_text())
    assert (exp["setup"], exp["seed"]) == ("fix", 2)
    got = (run / "logs/args.txt").read_text()
    for a in ("azr.seed=2", "check_region=answer", "partial_credit=True", "trainer.logger=['console']"):
        assert a in got
    seeds = next(run.glob("snapshot/*/seeds"))
    assert (seeds / "0.5b_coder_seed_io.jsonl").read_text() == "start\n"


def test_same_name_with_another_seed_is_refused(finished):
    env = dict(RUN=RUN, STEPS="100", SETUP="fix", SEED="3", SKIP_SMOKE="1", RUNS=str(finished / "runs"),
               PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"])
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], finished / "azr", **env)
    assert code == 1 and "started as fix seed 2" in out


def test_health_stop_ends_the_run_without_retries(finished, tmp_path):
    env = dict(RUN="smoke_bad", STEPS="6", SETUP="fix", SEED="1", RUNS=str(tmp_path / "runs"), VOLUME=str(tmp_path),
               HEALTH_AT="3", RETRY_WAIT="0", SCRIPT=str(ROOT / "tests/fake_train.sh"),
               PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"])
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], finished / "azr", **env)
    assert code == 1 and "STOPPED ON PURPOSE" in out and "attempt 2" not in out
    assert "stopped by the health check" in out


def test_compare_names_what_changed(world, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(world.run, other)
    exp = json.loads((other / "expected.json").read_text())
    (other / "expected.json").write_text(json.dumps(dict(exp, seed=5)))
    cfg = next(other.glob("outputs/config.*.json"))
    cfg.write_text('{"rollout": {"disable_cascade_attn": false}, "trainer": {"experiment_name": "z"}}')
    code, out = sh([sys.executable, ROOT / "tools/azrdata.py", "compare", world.run, other])
    assert code == 0 and "run.seed: 2  ->  5" in out and "disable_cascade_attn" in out and "experiment_name" not in out
    assert "2 differences" in out


def test_checkpoints_left_on_pod_are_not_safe(world):
    code, out = world("receive")
    assert code == 1 and "NO GOOD COPY" in out and "global_step_50_copy" in out and "DO NOT DELETE" in out


def test_corrupted_copy_is_caught(world):
    world("receive", "--checkpoints")
    f = next(world.store.rglob("model_*.pt"))
    data = bytearray(f.read_bytes())
    data[500] ^= 1  # same size, one bit different
    f.write_bytes(data)
    code, out = world("check")
    assert code == 1 and "NO GOOD COPY" in out and f.name in out


@pytest.mark.parametrize("pattern,message", [
    ("outputs/step00033.gen_code_o.*", "raw outputs for gen_code_o: 1 steps missing"),
    ("outputs/step00060.val.*", "validation outputs missing"),
    ("checkpoints/**/global_step_50_copy/actor/optim*", "checkpoint missing at step 50"),
    ("logs/train.*", "training log missing"),
])
def test_gaps_are_reported(world, pattern, message):
    for p in list(world.run.glob(pattern)):
        p.unlink()
    code, out = world("receive", "--checkpoints")
    assert code == 1 and message in out and "DO NOT DELETE" in out, out


def test_truncated_output_is_reported(world):
    p = next(world.run.glob("outputs/step00020.pred_code_i.*"))
    p.write_bytes(p.read_bytes()[:-20])
    code, out = world("receive", "--checkpoints")
    assert code == 1 and "unreadable output file" in out


def test_file_outside_the_run_folder_is_reported(world):
    (world.run.parent.parent / "audit_samples.jsonl").write_text("only copy")
    (world.run.parent.parent / "azr" / "new_result.jsonl").write_text("written in the code folder after the start")
    code, out = world("receive", "--checkpoints")
    assert code == 1 and "ONLY ON THE POD" in out and "audit_samples.jsonl" in out and "new_result.jsonl" in out


def test_unsaved_neighbour_run_blocks(world):
    other = world.run.parent / "other"
    other.mkdir()
    (other / "expected.json").write_text("{}")
    code, out = world("receive", "--checkpoints")
    assert code == 1 and "NOT SAFE YET: other" in out


def test_file_added_after_sealing_is_copied(world):
    (world.run / "late.txt").write_text("late")
    code, out = world("receive", "--checkpoints")
    assert code == 0 and (world.store / "late.txt").read_text() == "late"


def test_never_received_is_not_safe(world):
    code, out = world("check")
    assert code == 1 and "DO NOT DELETE" in out
