"""Vast.ai helper, with stand-ins for the CLI and ssh. Nothing is rented and no network is used."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

CLI = '''#!%s
import json, os, sys
a, state = sys.argv[1:], os.environ["STATE"]
open(state + "/key", "w").write(os.environ.get("VAST_API_KEY", ""))
open(state + "/calls", "a").write(json.dumps(a) + "\\n")
gone = os.path.exists(state + "/gone")
if a[:2] == ["show", "user"]: print(json.dumps({"credit": 5}))
if a[:2] == ["show", "instances"]:
    one = {"id": 7, "label": "azr", "gpu_name": "A100", "actual_status": "running", "dph_total": 0.94, "duration": 3600,
           "ssh_host": "h", "ssh_port": 22}
    print(json.dumps({"instances": [] if gone else [one]}))
if a[:2] == ["search", "offers"]:
    o = {"id": 1, "gpu_name": "A100_SXM4", "dph_total": 0.95, "inet_down": 900.0, "reliability": 0.99}
    print(json.dumps([o, dict(o, id=2, dph_total=9)]))
if a[:2] == ["create", "instance"]: print(json.dumps({"success": True, "new_contract": 7}))
if a[:2] == ["destroy", "instance"]: open(state + "/gone", "w")  # the real CLI prints nothing here
'''
SSH = '#!/bin/sh\necho "$@" >> "$STATE/ssh"\ncase "$*" in *"cat > "*) cat > "$STATE/sent";; *"tmux has-session"*"2>/dev/null"*) exit ${LIVE:-1};; esac\ncat "$STATE/listing" 2>/dev/null; true\n'


@pytest.fixture
def v(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()
    for name, text in {"vastai": CLI % sys.executable, "ssh": SSH}.items():
        (b / name).write_text(text)
        (b / name).chmod(0o755)
    (tmp_path / "data/runs/fix_s1").mkdir(parents=True)
    store = tmp_path / "data/store/fix_s1"
    store.mkdir(parents=True)
    (store / "a").write_text("x")
    sys.path.insert(0, str(ROOT / "tools"))
    from azrdata import hashes
    manifest = {"run": "fix_s1", "sealed": "T1", "gaps": [], "strays": [], "other_runs": [], "volume_checked": True,
                "files": {"a": hashes(store / "a")}}

    def run(*args, listing=None, receipt=None):
        if listing is not None:
            (tmp_path / "listing").write_text(listing)
        if receipt:
            (store / "MANIFEST.json").write_text(json.dumps(dict(manifest, **receipt.pop("manifest", {}))))
            receipt = {"safe_to_delete": True, "all_copied": True, "other_runs": [], "huggingface": None, "local": str(store), **receipt}
            (tmp_path / "data/runs/fix_s1/receipt.json").write_text(json.dumps(receipt))
        env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "STATE": str(tmp_path), "AZR_DATA": str(tmp_path / "data"),
               "AZR_ENV_FILE": str(tmp_path / ".env"), "HF_TOKEN": "", "VAST_API_KEY": "from-shell"}
        r = subprocess.run([sys.executable, ROOT / "tools/vast.py", *map(str, args)], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        return r.returncode, r.stdout
    run.calls = lambda: (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    run.ssh = lambda: (tmp_path / "ssh").read_text()
    return run


def test_check_and_offers(v):
    assert "Credit: $5.00" in v("check")[1]
    out = v("offers")[1]
    assert "$0.95/h" in out and "$9.00" not in out


def test_rent_needs_go(v):
    code, out = v("rent", 1)
    assert code and "Nothing rented" in out and not v.calls()
    assert "Rented instance 7" in v("rent", 1, "--go")[1]


SAFE = {"sealed": "T1"}
STOPPED = {"sealed": "T1", "manifest": {"gaps": ["stopped by the health check"]}}


@pytest.mark.parametrize("listing,receipt,why", [
    ("RUN fix_s1 T1\nEND\n", None, "never received"),
    ("RUN fix_s1 T1\nEND\n", STOPPED, "not fully saved"),
    ("RUN fix_s1 T2\nEND\n", SAFE, "changed after"),
    ("RUN fix_s1 unsealed\nEND\n", SAFE, "changed after"),
    ("RUN fix_s1 T1\nBUSY\nEND\n", SAFE, "still running"),
    ("", SAFE, "could not read"),
])
def test_destroy_refuses(v, listing, receipt, why):
    code, out = v("destroy", 7, "--go", listing=listing, receipt=receipt and dict(receipt))
    assert code and "NOT DELETED" in out and why in out and '"destroy"' not in v.calls()


def test_destroy_when_saved(v):
    ok = dict(listing="RUN fix_s1 T1\nEND\n", receipt=dict(SAFE))
    code, out = v("destroy", 7, **ok)
    assert code and "Add --go" in out and '"destroy"' not in v.calls()
    code, out = v("destroy", 7, "--go", **ok)
    assert code == 0 and "deleted" in out


def test_destroy_notices_a_missing_store_folder(v, tmp_path):
    import shutil
    ok = dict(listing="RUN fix_s1 T1\nEND\n", receipt=dict(SAFE))
    v("destroy", 7, **ok)
    shutil.rmtree(tmp_path / "data/store")  # or its drive was unplugged
    code, out = v("destroy", 7, "--go", listing=ok["listing"])
    assert code and "not in" in out and '"destroy"' not in v.calls(), out


def test_destroy_looks_at_the_copies_again(v, tmp_path):
    ok = dict(listing="RUN fix_s1 T1\nEND\n", receipt=dict(SAFE))
    (tmp_path / "data/store/fix_s1/a").unlink()  # deleted on the Mac after it was received
    code, out = v("destroy", 7, "--go", **ok)
    assert code and "NOT DELETED" in out and '"destroy"' not in v.calls()


def test_stopped_run_needs_accept_incomplete_and_real_copies(v, tmp_path):
    stopped = lambda: dict(listing="RUN fix_s1 T1\nEND\n", receipt=dict(STOPPED, safe_to_delete=False))
    assert "--accept-incomplete" in v("destroy", 7, "--go", **stopped())[1]
    (tmp_path / "data/store/fix_s1/a").write_text("y")
    assert "NOT DELETED" in v("destroy", 7, "--go", "--accept-incomplete", **stopped())[1] and '"destroy"' not in v.calls()
    (tmp_path / "data/store/fix_s1/a").write_text("x")
    code, out = v("destroy", 7, "--go", "--accept-incomplete", **stopped())
    assert code == 0 and "deleted" in out, out


def test_live_run_is_not_started_twice(v, tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE", "0")
    (tmp_path / ".env").write_text("HF_TOKEN=hf-secret\n")
    code, out = v("train", 7, "fix_s1", "--setup", "fix", "--seed", 1, "--steps", 200, "--hf", "me/azr")
    assert code and "already running" in out and not (tmp_path / "sent").exists()


def test_train_passes_setup_seed_and_extras(v):
    code, out = v("train", 7, "fix_s1", "--setup", "fix", "--seed", 2, "--steps", 200, "--", "a.b=1")
    assert code == 0, out
    for x in ("RUN=fix_s1", "SETUP=fix", "SEED=2", "STEPS=200", "a.b=1"):
        assert x in v.ssh()


def test_keys_come_from_env_file(v, tmp_path):
    (tmp_path / ".env").write_text("# note\nWANDB_API_KEY=w\nVAST_API_KEY='vast-secret'  # note\nHF_TOKEN=\n")
    v("offers")
    assert (tmp_path / "key").read_text() == "vast-secret"


def test_hf_token_is_never_on_a_command_line(v, tmp_path):
    args = ("train", 7, "fix_s1", "--setup", "fix", "--seed", 1, "--steps", 200, "--hf", "me/azr")
    code, out = v(*args)
    assert code and "needs HF_TOKEN" in out and not (tmp_path / "ssh").exists()
    (tmp_path / ".env").write_text("VAST_API_KEY=vast-secret\nexport HF_TOKEN=hf-secret\n")
    code, out = v(*args)
    assert code == 0 and (tmp_path / "sent").read_text() == "hf-secret", out
    assert "HF_REPO=me/azr" in v.ssh() and "rm -f /workspace/.hf_token" in v.ssh()
    assert "secret" not in v.ssh() + v.calls() + out


def test_smoke_is_named_after_setup_and_commit(v):
    code, out = v("smoke", 7, "--setup", "baseline", listing="abcdef12\n")
    assert code == 0 and "RUN=smoke_baseline_abcdef12" in v.ssh() and "STEPS=3" in v.ssh(), out


def test_login_file_is_private(tmp_path, monkeypatch):
    import vast
    monkeypatch.setattr(vast, "KEY_FILE", tmp_path / "vastai/vast_api_key")
    monkeypatch.setattr(vast.getpass, "getpass", lambda _: " secret \n")
    vast.login(None)
    assert vast.KEY_FILE.read_text() == "secret" and stat.S_IMODE(vast.KEY_FILE.stat().st_mode) == 0o600
