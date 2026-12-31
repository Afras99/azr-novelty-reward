#!/usr/bin/env python3
"""Rent, use and safely delete a Vast.ai GPU for AZR. Guide: VAST.md

  check                          test the keys in .env, show credit and what is running now
  login                          instead of .env: save the Vast key outside the repo, at a hidden prompt
  offers [--max-price 1.2]       list A100 80GB machines, cheapest first. Free
  rent OFFER --go                COSTS MONEY from here until destroy
  setup ID [--commit SHA]        clone the pushed code and build the environment
  smoke ID --setup fix           two real steps; must pass before a full run of that setup
  train ID RUN --setup fix --seed 1 --steps 200 [-- extra trainer settings]
  log ID RUN                     last lines of the training log
  receive ID RUN [--checkpoints] [--hf USER/REPO]   copy to the Mac and verify every file
  destroy ID --go                delete the machine; refuses while anything on it is not saved

Needs only Python 3.8+ and the official CLI: uv tool install vastai==1.15.1
"""
import argparse
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("AZR_DATA") or REPO.parent / "azr-experiment-data")
KEY_FILE = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vastai" / "vast_api_key"
SSH_KEY = os.environ.get("AZR_SSH_KEY", "~/.ssh/id_ed25519_personal")
GIT_URL = "https://github.com/Afras99/azr-novelty-reward.git"
IMAGE = "vastai/pytorch:2.5.1-cuda-12.4.1"  # has the CUDA 12 compiler flash-attn needs
QUERY = "gpu_name in [A100_SXM4,A100_PCIE] num_gpus=1 cpu_arch=amd64 gpu_ram>=79 cuda_max_good>=12.4 reliability>0.98 " \
        "direct_port_count>=1 inet_down>=200 disk_space>={disk}"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # tmux changes dots
ENV_FILE = Path(os.environ.get("AZR_ENV_FILE") or REPO / ".env")
KEYS = ("VAST_API_KEY", "HF_TOKEN")
TOKEN_ON_MACHINE = "/workspace/.hf_token"


def load_env(path):
    """Read our two keys from .env. They win over the shell, which may hold a token for another account."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        m = re.fullmatch(r"\s*(?:export\s+)?(\w+)\s*=\s*(.*?)\s*(?:\s#.*)?", line)
        if m and m[1] in KEYS and m[2].strip("'\""):
            os.environ[m[1]] = m[2].strip("'\"")


def vast(*args):
    """Run the official CLI and return its JSON."""
    try:
        r = subprocess.run(["vastai", *map(str, args), "--raw"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
    except FileNotFoundError:
        sys.exit("The Vast CLI is not installed. Run: uv tool install vastai==1.15.1")
    if r.returncode:
        sys.exit(f"vastai {args[0]} {args[1]} failed:\n{(r.stderr or r.stdout).strip()[-1500:]}")
    if args[0] == "destroy":  # prints nothing on success; destroy() lists the machines again to be sure
        return {}
    try:
        return json.loads(r.stdout)
    except ValueError:
        sys.exit(f"vastai {args[0]} {args[1]} failed:\n{(r.stderr + r.stdout).strip()[-1500:]}")


def rows(data):
    return data if isinstance(data, list) else data.get("instances") or []


def instance(id):
    for i in rows(vast("show", "instances")):
        if i["id"] == id:
            return i
    sys.exit(f"No instance {id} on this account. See: python3 tools/vast.py check")


def address(id):
    i = instance(id)
    ports = (i.get("ports") or {}).get("22/tcp")
    if i.get("public_ipaddr") and ports:
        return i["public_ipaddr"].strip(), ports[0]["HostPort"]
    if i.get("ssh_host") and i.get("ssh_port"):
        return i["ssh_host"], i["ssh_port"]
    sys.exit(f"Instance {id} is {i.get('actual_status')}, with no SSH address yet. Try again in a minute.")


def ssh(id, command, capture=False, send=None):
    host, port = address(id)
    return subprocess.run(["ssh", "-i", os.path.expanduser(SSH_KEY), "-p", str(port), "-o", "ConnectTimeout=20",
                           "-o", "StrictHostKeyChecking=accept-new", "-o", f"HostKeyAlias=vast-{id}", f"root@{host}", command],
                          stdout=subprocess.PIPE if capture else None, input=send, universal_newlines=True)


def login(a):
    key = getpass.getpass("Paste your Vast.ai API key (it will not show): ").strip()
    if not key:
        sys.exit("Nothing pasted, nothing saved.")
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(key)
    KEY_FILE.chmod(0o600)
    print(f"Saved to {KEY_FILE}, readable only by you. Next: python3 tools/vast.py check")


def hf_account():
    req = urllib.request.Request("https://huggingface.co/api/whoami-v2",
                                 headers={"User-Agent": "azrdata", "Authorization": "Bearer " + os.environ["HF_TOKEN"]})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["name"]
    except urllib.error.HTTPError as e:
        sys.exit(f"Hugging Face refused HF_TOKEN (HTTP {e.code}). Check it in {ENV_FILE}.")
    except OSError as e:
        sys.exit(f"Could not reach Hugging Face: {e}")


def check(a):
    user = vast("show", "user")
    print(f"Key works. Credit: ${float(user.get('credit') or 0):.2f}")
    running = rows(vast("show", "instances"))
    for i in running:
        print(f"  {i['id']}  {i.get('label') or '-'}  {i.get('gpu_name')}  {i.get('actual_status')}  "
              f"${i['dph_total']:.2f}/h  up {i['duration'] / 3600:.1f} h")
    if os.environ.get("HF_TOKEN"):
        print(f"Hugging Face token works. Account: {hf_account()}")
    else:
        print("No HF_TOKEN in .env, so --hf will not work.")
    print("Nothing is rented." if not running else "You are paying for the machines above, stopped ones included.")


def offers(a):
    found = vast("search", "offers", QUERY.format(disk=a.disk), "-o", "dph_total", "--storage", a.disk)
    found = [o for o in found if o["dph_total"] <= a.max_price][:10]
    for o in found:
        print(f"  {o['id']}  {o['gpu_name']}  ${o['dph_total']:.2f}/h  {o.get('geolocation')}  "
              f"down {o['inet_down']:.0f} Mbps  reliability {o['reliability2' if 'reliability2' in o else 'reliability']:.3f}")
    print(f"{len(found)} offers at or below ${a.max_price}/h with {a.disk} GB of disk")


def rent(a):
    if not a.go:
        sys.exit(f"Nothing rented. This would rent offer {a.offer} with {a.disk} GB of disk and bill until destroy. "
                 "Add --go once Afras has agreed to the price.")
    out = vast("create", "instance", a.offer, "--image", IMAGE, "--disk", a.disk, "--label", a.label, "--ssh",
               "--direct", "--cancel-unavail")
    if not out.get("success"):
        sys.exit(f"Not rented: {out}")
    print(f"Rented instance {out['new_contract']}. Billing has started. Next: python3 tools/vast.py setup {out['new_contract']}")


def setup(a):
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO, stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    commit = a.commit or git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        sys.exit(f"{commit} is not a commit id")
    if not a.commit and git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("There are uncommitted changes here, and the machine only gets pushed commits. Commit and push first.")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"Commit {commit[:8]} is not pushed, so the machine cannot get it. Push first.")
    r = ssh(a.id, f"set -e; cd /workspace; [ -d azr ] || git clone -q {GIT_URL} azr; cd azr; git fetch -q origin; "
                  f"git checkout -q {commit}; python3 tools/pod_setup.py")
    if r.returncode:
        sys.exit("Setup failed. The machine is still billing.")


def train(a):
    if not NAME.fullmatch(a.run):
        sys.exit("RUN may only hold letters, digits, dash and underscore")
    if a.hf and not os.environ.get("HF_TOKEN"):
        sys.exit(f"--hf needs HF_TOKEN in {ENV_FILE}. Nothing started.")
    # "=" asks tmux for this exact name; without it fix_s1 also matches fix_s10.
    if ssh(a.id, f"tmux has-session -t ={a.run} 2>/dev/null").returncode == 0:
        sys.exit(f"{a.run} is already running there. Follow it with: python3 tools/vast.py log {a.id} {a.run}")
    log = f"/workspace/runs/{a.run}/logs/launch.log"
    env = {"RUN": a.run, "SETUP": a.setup, "SEED": a.seed, "STEPS": a.steps, "HF_HOME": "/workspace/hf_cache"}
    token = ""
    if a.hf:
        env["HF_REPO"] = a.hf
        # Sent through stdin and deleted once read, so it is in no command line, log or saved file.
        if ssh(a.id, f"umask 077; cat > {TOKEN_ON_MACHINE}", send=os.environ["HF_TOKEN"]).returncode:
            sys.exit("Could not send the Hugging Face token. Nothing started.")
        token = f"export HF_TOKEN=$(cat {TOKEN_ON_MACHINE}) && rm -f {TOKEN_ON_MACHINE} && "
    inner = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + " bash tools/run_saved.sh " \
        + " ".join(map(shlex.quote, a.extra))
    inner = f"cd /workspace/azr && export PATH=/workspace/env/bin:$PATH && {token}{inner} 2>&1 | tee -a {log}"
    r = ssh(a.id, f"mkdir -p {os.path.dirname(log)}; tmux new-session -d -s {shlex.quote(a.run)} {shlex.quote(inner)} && sleep 20; "
                  f"rm -f {TOKEN_ON_MACHINE}; tail -n 15 {log}; tmux has-session -t ={a.run}")
    if r.returncode:
        sys.exit("Training is not running. The lines above say why.")
    print(f"Started. Follow it with: python3 tools/vast.py log {a.id} {a.run}")


def smoke(a):
    r = ssh(a.id, "git -C /workspace/azr rev-parse --short=8 HEAD", capture=True)
    commit = (r.stdout or "").strip()
    if r.returncode or not re.fullmatch(r"[0-9a-f]{8}", commit):
        sys.exit("Could not read the code version on the machine. Run setup first.")
    a.run, a.steps, a.seed, a.hf, a.extra = f"smoke_{a.setup}_{commit}", 3, 1, None, []
    train(a)
    print("It ends with DO NOT DELETE and no MISSING lines if it passed. A full run checks this by itself.")


def log(a):
    if not NAME.fullmatch(a.run):
        sys.exit("Not a run name")
    sys.exit(ssh(a.id, f"tail -n 40 /workspace/runs/{a.run}/logs/launch.log").returncode)


def receive(a):
    host, port = address(a.id)
    cmd = [sys.executable, str(REPO / "tools/azrdata.py"), "receive", a.run, "--from",
           f"root@{host}:/workspace/runs/{a.run}", "--port", str(port), "--key", SSH_KEY, "--alias", f"vast-{a.id}"]
    cmd += ["--checkpoints"] if a.checkpoints else []
    cmd += ["--hf", a.hf] if a.hf else []
    cmd += ["--store", a.store] if a.store else []
    sys.exit(subprocess.run(cmd, env={**os.environ, "AZR_DATA": str(DATA)}).returncode)


LIST_RUNS = r"""
for d in /workspace/runs/*/; do [ -f "$d/expected.json" ] || continue
  s=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sealed"])' "$d/MANIFEST.json" 2>/dev/null)
  case $(basename "$d") in smoke_*) continue;; esac
  echo "RUN $(basename "$d") ${s:-unsealed}"; done
pgrep -f '[m]ain_azr_ppo' >/dev/null && echo BUSY; echo END
"""


def recheck(listing):
    """Hash the copies again: a receipt says what was true when it was written, and copies can be deleted since.
    Returns the runs that could not be checked."""
    failed = []
    for name in (x.split()[1] for x in listing.split("\n") if x.startswith("RUN ")):
        try:
            r = json.loads((DATA / "runs" / name / "receipt.json").read_text())
        except (OSError, ValueError):
            continue
        print(f"Checking the copies of {name} again")
        receipt = DATA / "runs" / name / "receipt.json"
        old = receipt.rename(receipt.with_name("receipt.old.json"))  # only a check that finishes writes a new one
        subprocess.run([sys.executable, str(REPO / "tools/azrdata.py"), "check", name, "--store", str(Path(r["local"]).parent)]
                       + (["--hf", r["huggingface"]] if r["huggingface"] else []),
                       env={**os.environ, "AZR_DATA": str(DATA)}, stdout=subprocess.DEVNULL)
        if receipt.is_file():
            old.unlink()
        else:
            old.rename(receipt)
            failed.append(f"the copy of {name} is not in {r['local']} any more")
    return failed


def unsaved(listing, incomplete_ok=False):
    """Reasons not to delete the machine, from what is on it and the receipts on this Mac."""
    lines = listing.split("\n")
    if "END" not in lines:
        return ["could not read what is on the machine"]
    why = ["training is still running"] if "BUSY" in lines else []
    here = dict(x.split()[1:3] for x in lines if x.startswith("RUN "))
    for name, sealed in here.items():
        try:
            receipt = json.loads((DATA / "runs" / name / "receipt.json").read_text())
        except (OSError, ValueError):
            why.append(f"{name} was never received")
            continue
        if not receipt["safe_to_delete"] and not (incomplete_ok and receipt["all_copied"]):
            why.append(f"{name} is not fully saved" + (". Everything it has is copied, but the run is incomplete: "
                       "--accept-incomplete allows that" if receipt["all_copied"] else ""))
        elif set(receipt["other_runs"]) - set(here):
            why.append(f"runs outside /workspace/runs are on the machine: {sorted(set(receipt['other_runs']) - set(here))}")
        elif receipt["sealed"] != sealed:  # changed since, or another run with the same name
            why.append(f"{name} changed after it was last received")
    return why


def destroy(a):
    if not a.lose_everything:
        r = ssh(a.id, LIST_RUNS, capture=True)
        why = recheck(r.stdout or "") + unsaved(r.stdout or "", a.accept_incomplete) if r.returncode == 0 \
            else ["could not connect to the machine"]
        if why:
            sys.exit("NOT DELETED:\n" + "\n".join("  " + w for w in why))
        if "RUN " not in r.stdout:
            print("No saved runs are on this machine. Anything else in /workspace will be lost.")
    if not a.go:
        sys.exit(f"Not deleted. Add --go once Afras has agreed to delete instance {a.id}.")
    instance(a.id)
    vast("destroy", "instance", a.id, "--yes")
    left = [i["id"] for i in rows(vast("show", "instances"))]
    if a.id in left:
        sys.exit(f"Instance {a.id} is still listed. Check https://cloud.vast.ai/instances/")
    print(f"Instance {a.id} is deleted and billing for it has stopped. Still rented: {left or 'nothing'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login")
    sub.add_parser("check")
    s = sub.add_parser("offers")
    s.add_argument("--max-price", type=float, default=1.2)
    s.add_argument("--disk", type=int, default=100)
    s = sub.add_parser("rent")
    s.add_argument("offer", type=int)
    s.add_argument("--disk", type=int, default=100)
    s.add_argument("--label", default="azr")
    s.add_argument("--go", action="store_true")
    s = sub.add_parser("setup")
    s.add_argument("id", type=int)
    s.add_argument("--commit")
    s = sub.add_parser("train")
    s.add_argument("id", type=int)
    s.add_argument("run")
    s.add_argument("--setup", required=True, choices=["baseline", "fix", "whole_response"])
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--hf")
    s = sub.add_parser("smoke")
    s.add_argument("id", type=int)
    s.add_argument("--setup", required=True, choices=["baseline", "fix", "whole_response"])
    s = sub.add_parser("log")
    s.add_argument("id", type=int)
    s.add_argument("run")
    s = sub.add_parser("receive")
    s.add_argument("id", type=int)
    s.add_argument("run")
    s.add_argument("--checkpoints", action="store_true")
    s.add_argument("--hf")
    s.add_argument("--store", help="folder for the copies, for example on an external drive")
    s = sub.add_parser("destroy")
    s.add_argument("id", type=int)
    s.add_argument("--go", action="store_true")
    s.add_argument("--accept-incomplete", action="store_true", help="for a stopped or failed run whose files are all copied")
    s.add_argument("--lose-everything", action="store_true", help="skip the check for unsaved runs")
    argv = sys.argv[1:]  # everything after -- goes to the trainer
    cut = argv.index("--") if "--" in argv else len(argv)
    a = p.parse_args(argv[:cut])
    a.extra = argv[cut + 1:]
    load_env(ENV_FILE)
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
