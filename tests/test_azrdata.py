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
FAST = dict(RETRY_WAIT="0", WATCH_EVERY="0.2", MIN_FREE_GB="0", SCRIPT=str(ROOT / "tests/fake_train.sh"))


@pytest.fixture(scope="module", autouse=True)
def python_command(tmp_path_factory):
    """The rented machine has `python`; a Mac may only have python3."""
    d = tmp_path_factory.mktemp("python")
    (d / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (d / "python").chmod(0o755)
    old = os.environ["PATH"]
    os.environ["PATH"] = f"{d}:{old}"
    yield
    os.environ["PATH"] = old


def sh(cmd, cwd=None, **env):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **env},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout


@pytest.fixture(scope="module")
def finished(tmp_path_factory, python_command):
    """A 100-step run that crashes at step 57 and resumes, made through run_saved.sh."""
    vol = tmp_path_factory.mktemp("vol")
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
    env = dict(RUN=RUN, STEPS="100", SETUP="fix", SEED="2", RUNS=str(vol / "runs"), VOLUME=str(vol), CRASH_AT="57", **FAST)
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
    env = dict(RUN=RUN, STEPS="100", SETUP="fix", SEED="3", SKIP_SMOKE="1", RUNS=str(finished / "runs"), **FAST)
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], finished / "azr", **env)
    assert code == 1 and "started as fix seed 2" in out


def test_health_stop_ends_the_run_without_retries(finished, tmp_path):
    env = dict(RUN="smoke_bad", STEPS="6", SETUP="fix", SEED="1", RUNS=str(tmp_path / "runs"), VOLUME=str(tmp_path),
               HEALTH_AT="3", **FAST)
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], finished / "azr", **env)
    assert code == 1 and "STOPPED ON PURPOSE" in out and "attempt 2" not in out
    assert "stopped by the health check" in out


def test_compare_names_what_changed(world, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(world.run, other)
    exp = json.loads((other / "expected.json").read_text())
    (other / "expected.json").write_text(json.dumps(dict(exp, seed=5)))
    cfg = min(other.glob("outputs/config.*.json"))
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
    ("checkpoints/**/global_step_50_copy/actor/optim*", "checkpoint missing or cut off at step 50"),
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


def test_unsaved_neighbour_run_blocks_the_machine_but_not_the_run(world):
    other = world.run.parent / "other"
    other.mkdir()
    (other / "expected.json").write_text("{}")
    code, out = world("receive", "--checkpoints")
    assert code == 1 and "DO NOT DELETE the machine: other" in out and "SAFE TO DELETE" not in out
    assert json.loads((world.home / f"runs/{RUN}/receipt.json").read_text())["safe_to_delete"]  # or two runs deadlock


def test_file_added_after_sealing_is_copied(world):
    (world.run / "late.txt").write_text("late")
    code, out = world("receive", "--checkpoints")
    assert code == 0 and (world.store / "late.txt").read_text() == "late"


def test_never_received_is_not_safe(world):
    code, out = world("check")
    assert code == 1 and "DO NOT DELETE" in out


def small_run(finished, tmp_path, run="smoke_x", steps=30, **env):
    env = dict(RUN=run, STEPS=str(steps), SETUP="fix", SEED="1", RUNS=str(tmp_path / "runs"), VOLUME=str(tmp_path), **FAST, **env)
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], finished / "azr", **env)
    return code, out, tmp_path / "runs" / run


def test_crash_while_saving_continues_from_the_previous_checkpoint(finished, tmp_path):
    code, out, _ = small_run(finished, tmp_path, CRASH_SAVING="20")
    assert code == 0 and "starting at 11" in out and out.count("starting at 1\n") == 1, out


def test_lost_checkpoint_never_restarts_from_zero(finished, tmp_path):
    code, out, run = small_run(finished, tmp_path)
    assert code == 0, out
    for d in run.glob("checkpoints/**/global_step_*"):
        shutil.rmtree(d)
    code, out, _ = small_run(finished, tmp_path, steps=40)
    assert code == 1 and "Not starting again from step 0" in out and "starting at" not in out


def test_lost_rolling_checkpoint_comes_back_from_the_kept_copy(world):
    ck = world.run / "checkpoints/sub"
    shutil.rmtree(ck / "global_step_100")
    (ck / "latest_checkpointed_iteration.txt").write_text("")  # killed while writing it
    code, out = sh([sys.executable, ROOT / "tools/azrdata.py", "resume", world.run])
    assert code == 0 and "step 100" in out
    assert (ck / "global_step_100/actor/model_world_size_1_rank_0.pt").is_file()
    assert (ck / "latest_checkpointed_iteration.txt").read_text() == "100"


def test_cut_off_final_checkpoint_is_not_safe_and_retries_end(finished, tmp_path):
    code, out, _ = small_run(finished, tmp_path, NEVER_SAVES="30")
    assert code == 1 and "cut off at step 30" in out and "GIVING UP" in out and "attempt 4" not in out, out


def test_hang_is_stopped_and_resumed(finished, tmp_path):
    code, out, _ = small_run(finished, tmp_path, HANG_AT="15", HANG_MIN="0.05")
    assert code == 0 and "wrote nothing for" in out and "starting at 11" in out, out


def test_smoke_run_fails_on_damaged_sampling(finished, tmp_path):
    code, out, _ = small_run(finished, tmp_path, steps=3, GAP="0.7")
    assert code == 1 and "sampling is damaged" in out


def test_another_commit_under_the_same_name_is_refused(world):
    env = dict(RUN=RUN, STEPS="100", SETUP="fix", SEED="2", SKIP_SMOKE="1", RUNS=str(world.run.parent),
               VOLUME=str(world.run.parent.parent), **FAST)
    repo = world.run.parent.parent / "azr"
    sh(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-qm", "y"], repo)
    code, out = sh(["bash", ROOT / "tools/run_saved.sh"], repo, **env)
    assert code == 1 and "was started at commit" in out


def test_step_counts_and_names_that_cannot_work_are_refused(finished, tmp_path):
    assert "would not save a checkpoint" in small_run(finished, tmp_path, steps=201)[1]
    assert "RUN may only hold" in small_run(finished, tmp_path, run="fix.s1")[1]


def test_fork_continues_from_a_saved_checkpoint(finished, tmp_path, world):
    new = tmp_path / "runs/smoke_fork"
    code, out = sh([sys.executable, ROOT / "tools/azrdata.py", "fork", world.run, new, "--step", "50"])
    assert code == 0, out
    code, out, run = small_run(finished, tmp_path, run="smoke_fork", steps=60, SKIP_SMOKE="1")
    assert code == 0 and "starting at 51" in out, out
    assert json.loads((run / "expected.json").read_text())["forked_from"] == {"run": RUN, "step": 50}


def test_stopped_run_is_copied_but_not_complete(world):
    (world.run / "outputs/HEALTH_STOP").write_text("gap")
    code, out = world("receive", "--checkpoints")
    r = json.loads((world.home / f"runs/{RUN}/receipt.json").read_text())
    assert code == 1 and r["all_copied"] and not r["safe_to_delete"] and "--accept-incomplete" in out


def test_package_list_is_real(finished):
    text = next((finished / "runs" / RUN).glob("snapshot/*/pip_freeze.txt")).read_text()
    assert "pytest==" in text


def test_refused_launch_is_not_a_stray(world):
    log = world.run.parent / "typo/logs/launch.log"
    log.parent.mkdir(parents=True)
    log.write_text("STOP")
    assert world("receive", "--checkpoints")[0] == 0


class Hub:
    """Stands in for Hugging Face."""
    def __init__(self): self.names = set()
    def create_repo(self, *a, **k): pass
    def repo_info(self, *a, **k): return type("R", (), {"private": True})
    def upload_folder(self, allow_patterns, **k): self.names |= set(allow_patterns)


def test_rolling_checkpoints_are_not_uploaded_after_a_mid_run_receive(world, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import azrdata
    hub = Hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", type("M", (), {"HfApi": lambda: hub}))
    for d in world.run.glob("checkpoints/**/global_step_100_copy"):
        shutil.rmtree(d)
    args = type("A", (), dict(run_dir=str(world.run), hf="a/b", every=0, final=False))
    assert (world.run / "MANIFEST.json").is_file()
    azrdata.push(args)
    assert not any("global_step_100/" in n for n in hub.names) and any("global_step_50_copy" in n for n in hub.names)
    args.final = True
    azrdata.push(args)
    assert any("global_step_100/" in n for n in hub.names) and "MANIFEST.json" in hub.names


def test_checkpoint_without_its_last_files_is_not_used(world):
    ck = world.run / "checkpoints/sub"
    shutil.rmtree(ck / "global_step_100_copy")
    next(ck.glob("global_step_100/actor/extra_state_*")).unlink()  # verl writes this after the optimizer
    code, out = sh([sys.executable, ROOT / "tools/azrdata.py", "resume", world.run])
    assert code == 0 and "step 50" in out and not (ck / "global_step_100").exists()


def test_interrupted_keeping_of_a_checkpoint_is_finished_on_resume(world):
    ck = world.run / "checkpoints/sub"
    (ck / "global_step_100_copy").rename(ck / "global_step_100_copy.tmp.1.ab")
    code, out = sh([sys.executable, ROOT / "tools/azrdata.py", "resume", world.run])
    assert code == 0 and (ck / "global_step_100_copy/data.pt").is_file() and not list(ck.glob("*.tmp.*"))


def test_run_that_fails_from_the_start_gets_two_retries(finished, tmp_path):
    code, out, _ = small_run(finished, tmp_path, NEVER_SAVES="10")
    assert code == 1 and "attempt 3 from" in out and "attempt 4" not in out and "GIVING UP" in out


def test_closing_the_terminal_ends_training(finished, tmp_path):
    """As when the tmux session is killed: the script and the tee it prints to both get HUP."""
    import signal
    import time
    env = dict(os.environ, RUN="smoke_h", STEPS="30", SETUP="fix", SEED="1", RUNS=str(tmp_path / "runs"),
               VOLUME=str(tmp_path), HANG_AT="5", **FAST)
    p = subprocess.Popen(f"bash {ROOT}/tools/run_saved.sh 2>&1 | tee {tmp_path}/launch.log", shell=True, env=env,
                         cwd=finished / "azr", start_new_session=True, stdout=subprocess.DEVNULL)
    alive = lambda: str(tmp_path) in subprocess.run(["ps", "-eo", "args"], stdout=subprocess.PIPE).stdout.decode()
    out = tmp_path / "runs/smoke_h/outputs/metrics.jsonl"
    end = time.time() + 30
    while time.time() < end and not (out.is_file() and len(out.read_text().splitlines()) == 4):
        time.sleep(0.2)
    os.killpg(p.pid, signal.SIGHUP)
    p.wait(20)
    end = time.time() + 10
    while alive() and time.time() < end:
        time.sleep(0.2)
    assert not alive()
