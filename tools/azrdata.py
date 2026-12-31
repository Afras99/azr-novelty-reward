#!/usr/bin/env python3
"""Keep every AZR run: snapshot it, list it, copy it off the pod, and prove the copies are right.

On the pod (run_saved.sh calls these):
  start RUN_DIR --repo DIR --steps N     save code, packages, GPU and seed pools before training
  seal  RUN_DIR [--volume /workspace]    hash every file, and report gaps and files left outside
  push  RUN_DIR --hf USER/REPO [--final]          upload to a private Hugging Face dataset repo
  passed RUN_DIR                         did this run finish with nothing missing
  resume RUN_DIR                         make sure the newest whole checkpoint is the one training will load

Anywhere:
  fork OLD_DIR NEW_DIR --step 50         start folder for a new run that continues from a saved checkpoint

On the Mac:
  receive RUN --from root@IP:/workspace/runs/RUN --port P [--hf USER/REPO] [--checkpoints]
  check   RUN [--hf USER/REPO]           re-hash the copies; says SAFE or DO NOT DELETE
  index                                  rebuild INDEX.md
  compare RUN RUN                        what differs: setup, seed, code, settings, packages, GPU

Needs only Python 3.8+. `push` also needs huggingface_hub, which the azr environment has.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

# `receive` runs this file on the pod through stdin, where __file__ does not exist.
# AZR_DATA is the private azr-experiment-data folder, where receipts and copies go.
HOME = Path(globals().get("__file__", "./x/x")).resolve().parent.parent
if (HOME / "AGENTS.md").is_file():  # in the public code repo: use the private folder next to it
    HOME = HOME.parent / "azr-experiment-data"
ROOT = Path(os.environ.get("AZR_DATA") or HOME)
MANIFEST, FORK = "MANIFEST.json", "forked_from.json"
KINDS = [f"{role}_code_{t}" for t in "iof" for role in ("gen", "pred")]
LATEST = "latest_checkpointed_iteration.txt"
OUTPUT_NAME = re.compile(r"step(\d+)\.(.+)\.(\d{8}T\d{6})\.(\d+)\.jsonl\.gz$")
# uv environments have no pip.
PACKAGES = ("from importlib.metadata import distributions as d; "
            "print(*sorted({f'{x.metadata[\"Name\"]}=={x.version}' for x in d()}, key=str.lower), sep='\\n')")
GAP_LIMIT = 0.25  # as in utils/health.py
SPARE_BYTES = 5 * 1024 ** 3
# Reinstallable or shared, so not worth reporting as "only on the pod".
SKIP_ON_VOLUME = {"miniconda3", "hf_cache", ".hf_home", ".uv", "__pycache__", ".git", ".cache", "node_modules", "lost+found"}
SKIP_FILES = {".env", ".hf_token", "env.sh", "miniconda.sh", ".DS_Store"}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gb(n):
    return f"{n / 1024 ** 3:.2f} GB"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def hashes(path):
    """sha256 for our checks, plus the git blob id, which is all Hugging Face reports for small files."""
    size = path.stat().st_size
    sha, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            sha.update(chunk)
            blob.update(chunk)
    return {"bytes": size, "sha256": sha.hexdigest(), "git_sha1": blob.hexdigest()}


def shell(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return r.returncode, r.stdout.decode(errors="replace")


# ---------------------------------------------------------------- on the pod

def start(a):
    run, repo = Path(a.run_dir), Path(a.repo)
    snap = run / "snapshot" / time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    snap.mkdir(parents=True)
    code, commit = shell(["git", "rev-parse", "HEAD"], repo)
    if code:
        sys.exit(f"{repo} is not a git repository, so the code version cannot be recorded")
    (snap / "commit.txt").write_text(commit)
    (snap / "uncommitted.diff").write_text(shell(["git", "diff", "HEAD"], repo)[1])
    # Tracked and new files, but nothing gitignored and no .env, so no keys are copied.
    names = shell(["git", "ls-files", "-co", "--exclude-standard"], repo)[1].splitlines()
    with tarfile.open(snap / "code.tar.gz", "w:gz") as tar:
        for n in names:
            p = repo / n
            if p.is_file() and not p.name.startswith(".env") and p.stat().st_size < 5_000_000:
                tar.add(p, n)
    for name, cmd in {"pip_freeze.txt": [sys.executable, "-c", PACKAGES], "gpu.txt": ["nvidia-smi"]}.items():
        try:
            code, out = shell(cmd)
        except OSError as e:
            code, out = 1, str(e)
        (snap / name).write_text(out)
        if code:
            print(f"WARNING: could not record {name}: {out.strip()[:200]}")
    copy_seeds(repo, snap / "seeds")
    # The evaluation set is built on the pod and gitignored, so it is not in the code snapshot.
    for p in sorted((repo / "data/code_reason").glob("*.parquet")):
        (snap / "eval_data").mkdir(exist_ok=True)
        shutil.copy2(p, snap / "eval_data" / p.name)
    # A resumed run is no longer sealed, so rolling checkpoints must not be uploaded again.
    if (run / MANIFEST).is_file():
        (run / MANIFEST).unlink()
    write_json(run / "expected.json", {
        "run": run.name, "steps": a.steps, "samples_per_step": a.batch, "kinds": KINDS,
        "checkpoint_every": a.checkpoint_every, "val_every": a.val_every, "started": now(),
        "command": a.command, "setup": a.setup, "seed": a.seed,
        "forked_from": json.loads((run / FORK).read_text()) if (run / FORK).is_file() else None,
    })
    print(f"Snapshot saved to {snap}")


def copy_seeds(repo, dst):
    # Training rewrites these files in place, so the starting versions exist only if copied now.
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted((repo / "data").glob("0.5b_coder_*seed_io.jsonl")):
        shutil.copy2(p, dst / p.name)


def whole(ckpt):
    """True if every file verl loads is there and complete. torch.save writes a zip, whose index comes last, so a
    cut-off file fails this without being read."""
    files = [list(ckpt.glob(x)) for x in ("actor/model_*.pt", "actor/optim_*.pt", "actor/extra_state_*.pt", "data.pt")]
    return all(files) and all(zipfile.is_zipfile(p) for group in files for p in group)


def checkpoints(run):
    """(step, folder) of every whole checkpoint, oldest first; the trainer's own folder before its _copy."""
    found = ((re.fullmatch(r"global_step_(\d+)(_copy)?", d.name), d) for d in run.glob("checkpoints/**/global_step_*"))
    return sorted((int(m[1]), d) for m, d in found if m and whole(d))


def link_tree(src, dst):
    """Copy a folder without using more disk where the disk allows it. Checkpoint files are never edited in place."""
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, copy_function=link)


def set_latest(folder, step):
    tmp = folder / "latest.tmp"
    tmp.write_text(str(step))
    os.replace(tmp, folder / LATEST)


def resume(a):
    """Before each attempt. verl starts from step 0 without a word if the checkpoint it expects is gone or cut off."""
    run = Path(a.run_dir)
    good = checkpoints(run)
    marks = list(run.glob(f"checkpoints/**/{LATEST}"))
    if not good:
        if marks or list(run.glob("checkpoints/**/global_step_*_copy")):
            print("STOP: this run saved checkpoints, but none is whole. Not starting again from step 0.")
            return 1
        for p in run.glob("checkpoints/**/datasets.pkl"):  # programs from an attempt that never saved a checkpoint
            p.unlink()
        return 0
    step = good[-1][0]
    src = next(d for s, d in good if s == step)
    home, dst = src.parent, src.parent / f"global_step_{step}"
    if src != dst:
        link_tree(src, dst)
    for d in home.glob("global_step_*_copy.tmp.*"):  # a crash while a checkpoint was being copied for keeping
        shutil.rmtree(d)
    kept = {s for s, d in good if d.name.endswith("_copy")}
    for s, d in good:
        if s % 50 == 0 and s not in kept:
            shutil.rmtree(home / f"global_step_{s}_copy", ignore_errors=True)
            link_tree(d, home / f"global_step_{s}_copy")
    for d in home.glob("global_step_*"):  # after a restart verl forgets its older checkpoints, so remove them here
        m = re.fullmatch(r"global_step_(\d+)", d.name)
        if m and (not whole(d) or int(m[1]) < step):
            shutil.rmtree(d)
    if not (home / LATEST).is_file() or (home / LATEST).read_text().strip() != str(step):
        print(f"Newest whole checkpoint is step {step}. Training will continue from there.")
        set_latest(home, step)
    return 0


def fork(a):
    old, new = Path(a.old), Path(a.new)
    if new.exists():
        sys.exit(f"{new} already exists")
    src = next((d for s, d in checkpoints(old) if s == a.step), None)
    if not src:
        sys.exit(f"No whole checkpoint at step {a.step} in {old}. There are: {sorted({s for s, _ in checkpoints(old)})}")
    home = new / src.parent.relative_to(old)
    link_tree(src, home / f"global_step_{a.step}")
    # The pool file holds every program with its step. Training drops those newer than the checkpoint.
    (home / "datasets").mkdir()
    shutil.copy2(src.parent / "datasets/datasets.pkl", home / "datasets/datasets.pkl")
    set_latest(home, a.step)
    write_json(new / FORK, {"run": old.name, "step": a.step})
    print(f"{new} is ready. Start it with RUN={new.name} and the setup and seed you want.")
    return 0


def run_files(run, sealed):
    """Files that belong to the saved run. The trainer's own checkpoints are skipped while training is still going,
    because the trainer deletes them, and afterwards when a whole _copy of that step or a later one exists."""
    kept = max((s for s, d in checkpoints(run) if d.name.endswith("_copy")), default=-1) if sealed else 0
    out = []
    for p in sorted(run.rglob("*")):
        rel = p.relative_to(run)
        if not p.is_file() or p.is_symlink() or p.name.endswith(".tmp") or str(rel) == MANIFEST:
            continue
        skip = False
        for part in rel.parts:
            if "_copy.tmp." in part:
                skip = True
            if re.fullmatch(r"global_step_\d+", part):
                skip = skip or not sealed or int(part.split("_")[-1]) <= kept
        if not skip:
            out.append(rel.as_posix())
    return out


def find_gaps(run):
    """What a complete run should have and this one does not."""
    try:
        exp = json.loads((run / "expected.json").read_text())
    except FileNotFoundError:
        return ["expected.json is missing, so completeness cannot be checked"]
    gaps, best = [], {}
    begin = (exp.get("forked_from") or {}).get("step", 0)  # a forked run has no files before its first step
    for p in (run / "outputs").glob("*.jsonl.gz"):
        m = OUTPUT_NAME.match(p.name)
        if not m:
            continue
        try:
            with gzip.open(p, "rt") as f:
                rows = sum(1 for line in f if json.loads(line)["response_ids"] is not None)
        except (OSError, EOFError, ValueError, KeyError) as e:
            gaps.append(f"unreadable output file {p.name}: {e}")
            continue
        key = (int(m[1]), m[2])
        best[key] = max(best.get(key, 0), rows)
    # The trainer stops as soon as the counter reaches the total, so the last trained step is steps - 1.
    for kind in exp["kinds"]:
        bad = [s for s in range(begin + 1, exp["steps"]) if best.get((s, kind), 0) < exp["samples_per_step"]]
        if bad:
            gaps.append(f"raw outputs for {kind}: {len(bad)} steps missing or short (first {bad[:5]})")
    vals = [s for s in range(0, exp["steps"] + 1, exp["val_every"]) if s >= begin + bool(begin) and (s, "val") not in best]
    if vals:
        gaps.append(f"validation outputs missing at steps {vals}")
    try:
        rows = [json.loads(x) for x in (run / "outputs/metrics.jsonl").read_text().splitlines()]
        logged = {r["step"] for r in rows}
    except (OSError, ValueError, KeyError) as e:
        rows, logged = [], set()
        gaps.append(f"metrics.jsonl cannot be read: {e}")
    if run.name.startswith("smoke_"):  # too short for the training loop's own check, which waits for 3 steps
        gaps += [f"sampling is damaged: {k} is {v:.3f} at step {r['step']}, healthy is near 0"
                 for r in rows for k, v in r.items() if k.endswith("/sampling_gap") and not abs(v) <= GAP_LIMIT]
    lost = [s for s in range(begin + 1, exp["steps"]) if s not in logged]
    if lost:
        gaps.append(f"metrics missing for {len(lost)} steps (first {lost[:5]})")
    if (run / "outputs/HEALTH_STOP").is_file():
        gaps.append("stopped by the health check: " + (run / "outputs/HEALTH_STOP").read_text().strip())
    want = sorted(set(range(exp["checkpoint_every"], exp["steps"] + 1, exp["checkpoint_every"])) | {exp["steps"]})
    have = {s for s, _ in checkpoints(run)}
    gaps += [f"checkpoint missing or cut off at step {s}" for s in want if s > begin and s not in have]
    if [p.read_text().strip() for p in run.glob(f"checkpoints/**/{LATEST}")] != [str(exp["steps"])]:
        gaps.append(f"training did not record a finished checkpoint at step {exp['steps']}")
    for what, pattern in {"task pool": "checkpoints/**/datasets.pkl", "training log": "logs/train.*.log",
                          "resolved config": "outputs/config.*.json", "code snapshot": "snapshot/*/code.tar.gz",
                          "package list": "snapshot/*/pip_freeze.txt",
                          "starting seed pool": "snapshot/*/seeds/*.jsonl"}.items():
        if not any(p.stat().st_size for p in run.glob(pattern)):
            gaps.append(f"{what} missing ({pattern})")
    return gaps


def find_strays(volume, run, files):
    """Files on the volume that are not in this run, plus the names of other saved runs there."""
    in_run = {}
    for f in files.values():
        in_run.setdefault(f["bytes"], set()).add(f["sha256"])
    snapshotted = set()
    for t in run.glob("snapshot/*/code.tar.gz"):
        with tarfile.open(t) as tar:
            snapshotted |= {(m.name, m.size, int(m.mtime)) for m in tar.getmembers()}
    strays, others = [], []
    for base, dirs, names in os.walk(volume):
        base = Path(base)
        if (base / "expected.json").is_file():
            if base.resolve() != run.resolve() and not base.name.startswith("smoke_"):
                others.append(base.name)
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in SKIP_ON_VOLUME and not (base / d / "pyvenv.cfg").is_file()]
        repo = next((d for d in (base, *base.parents) if (d / ".git").exists()), None)
        committed = set()
        if repo:
            # Unchanged committed files came from the Mac. Anything newer has to be in the snapshot.
            changed = set(shell(["git", "diff", "--name-only", "HEAD"], repo)[1].splitlines())
            folder = [] if base == repo else [base.relative_to(repo).as_posix() + "/"]
            listed = shell(["git", "ls-tree", "--name-only", "--full-tree", "HEAD"] + folder, repo)[1]
            committed = set(listed.splitlines()) - changed
        for n in names:
            p = base / n
            if n in SKIP_FILES or p.is_symlink() or not p.is_file():
                continue
            if n == "launch.log" and base.name == "logs":  # a run that was refused before it started
                continue
            st = p.stat()
            rel = p.relative_to(repo).as_posix() if repo else None
            if rel in committed or (rel, st.st_size, int(st.st_mtime)) in snapshotted:
                continue
            if st.st_size in in_run and hashes(p)["sha256"] in in_run[st.st_size]:
                continue
            strays.append({"path": str(p), "bytes": st.st_size})
    return sorted(strays, key=lambda x: x["path"]), sorted(others)


def seal(a):
    run = Path(a.run_dir)
    old = {}
    if (run / MANIFEST).is_file():
        old = json.loads((run / MANIFEST).read_text())["files"]
    files = {}
    for rel in run_files(run, sealed=True):
        p = run / rel
        st = p.stat()
        known = old.get(rel)
        # Checkpoints are 6 GB each. Reuse a hash only when size and nanosecond mtime are unchanged.
        if known and known["bytes"] == st.st_size and known["mtime_ns"] == st.st_mtime_ns:
            files[rel] = known
        else:
            files[rel] = dict(hashes(p), mtime_ns=st.st_mtime_ns)
    gaps = find_gaps(run)
    strays, others = find_strays(a.volume, run, files) if a.volume else ([], [])
    write_json(run / MANIFEST, {"run": run.name, "sealed": now(), "gaps": gaps, "strays": strays, "other_runs": others,
                                "volume_checked": bool(a.volume), "files": files})
    print(f"{len(files)} files, {gb(sum(f['bytes'] for f in files.values()))}")
    report(gaps, strays, bool(a.volume))
    return 1 if gaps else 0


def passed(a):
    run = Path(a.run_dir)
    if not (run / MANIFEST).is_file():
        print(f"{run.name} has not finished")
        return 1
    gaps = json.loads((run / MANIFEST).read_text())["gaps"]
    for g in gaps:
        print(f"{run.name}: {g}")
    return 1 if gaps else 0


def facts(run):
    """Everything that decides what a run does, as flat name -> value."""
    out = {}

    def flat(prefix, x):
        if isinstance(x, dict):
            for k, v in x.items():
                flat(f"{prefix}.{k}", v)
        else:
            out[prefix] = json.dumps(x)
    exp = json.loads((run / "expected.json").read_text())
    flat("run", {k: exp.get(k) for k in ("setup", "seed", "steps")})
    # The first launch is the one that defines the run.
    for p in sorted((run / "outputs").glob("config.*.json"))[:1]:
        flat("config", json.loads(p.read_text()))
    for snap in sorted((run / "snapshot").glob("*"))[:1]:
        out["code.commit"] = (snap / "commit.txt").read_text().strip()
        out["code.uncommitted"] = hashlib.sha256((snap / "uncommitted.diff").read_bytes()).hexdigest()[:12]
        for line in (snap / "pip_freeze.txt").read_text().splitlines():
            name, _, version = line.partition("==")
            out[f"package.{name}"] = version
        gpu = re.search(r"(NVIDIA|Tesla) [\w -]+?(?=  )", (snap / "gpu.txt").read_text())
        out["gpu"] = gpu[0] if gpu else "unknown"
        for p in sorted((snap / "seeds").glob("*")) + sorted((snap / "eval_data").glob("*")):
            out[f"data.{p.name}"] = hashes(p)["sha256"][:12]
    return out


def compare(a):
    where = lambda r: Path(r) if (Path(r) / "expected.json").is_file() else ROOT / "store" / r
    x, y = facts(where(a.first)), facts(where(a.second))
    named = re.compile(r"experiment_name|local_dir|data_dir|wandb")  # differ in every run by design
    diff = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k) and not named.search(k)]
    for k in diff:
        print(f"{k}: {x.get(k, '(absent)')}  ->  {y.get(k, '(absent)')}")
    print(f"{len(diff)} differences in {len(set(x) | set(y))} recorded facts")
    return 0


def report(gaps, strays, volume_checked):
    for g in gaps:
        print(f"MISSING FROM THE RUN: {g}")
    for s in strays[:20]:
        print(f"ONLY ON THE POD: {s['path']} ({s['bytes']} bytes)")
    if len(strays) > 20:
        print(f"ONLY ON THE POD: and {len(strays) - 20} more, listed in {MANIFEST}")
    if not volume_checked:
        print("NOTE: the rest of the volume was not checked (no --volume)")


def push(a):
    from huggingface_hub import HfApi
    run, api = Path(a.run_dir), HfApi()
    api.create_repo(a.hf, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(a.hf, repo_type="dataset").private:
        sys.exit(f"{a.hf} is public. Refusing to upload.")
    while True:
        sealed = a.final  # `receive` also seals a run that is still training, so the file list alone says nothing
        names = run_files(run, sealed) + ([MANIFEST] if sealed and (run / MANIFEST).is_file() else [])
        try:
            api.upload_folder(repo_id=a.hf, repo_type="dataset", folder_path=str(run), path_in_repo=run.name,
                              allow_patterns=names, commit_message=f"{run.name} {now()}")
            print(f"{now()} uploaded {len(names)} files to {a.hf}")
        except Exception as e:  # a network failure must not end the loop; `check` decides what is safe
            print(f"{now()} UPLOAD FAILED: {e}", file=sys.stderr)
            if not a.every:
                return 1
        if not a.every:
            return 0
        time.sleep(a.every)


# ---------------------------------------------------------------- checking copies

def hf_files(repo, run):
    """path -> file entry for one run, straight from the Hub, so this works without huggingface_hub."""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(run)}?recursive=true"
    headers = {"User-Agent": "azrdata"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    out = {}
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            for e in json.load(r):
                if e["type"] == "file":
                    out[e["path"][len(run) + 1:]] = e
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt[1] if nxt else None
    return out


def on_hf(entry, want):
    if entry is None or entry["size"] != want["bytes"]:
        return False
    lfs = entry.get("lfs")
    return lfs["oid"] == want["sha256"] if lfs else entry["oid"] == want["git_sha1"]


def check_copies(manifest, local, repo):
    """Re-hash the local copy and compare the Hugging Face copy. Returns path -> list of good places."""
    remote = {}
    if repo:
        try:
            remote = hf_files(repo, manifest["run"])
        except (urllib.error.URLError, OSError) as e:
            print(f"Could not read {repo} on Hugging Face: {e}")
    places = {}
    for rel, want in manifest["files"].items():
        good = []
        p = local / rel
        if p.is_file() and p.stat().st_size == want["bytes"] and hashes(p)["sha256"] == want["sha256"]:
            good.append("laptop")
        if on_hf(remote.get(rel), want):
            good.append("huggingface")
        places[rel] = good
    return places


def check(a):
    local = Path(a.store) / a.run
    try:
        manifest = json.loads((local / MANIFEST).read_text())
    except FileNotFoundError:
        print(f"DO NOT DELETE. No {MANIFEST} for {a.run} in {local}. Run `receive` first.")
        return 1
    places = check_copies(manifest, local, a.hf)
    lost = [r for r, good in places.items() if not good]
    for r in lost[:20]:
        print(f"NO GOOD COPY: {r}")
    if len(lost) > 20:
        print(f"NO GOOD COPY: and {len(lost) - 20} more")
    report(manifest["gaps"], manifest["strays"], manifest["volume_checked"])
    waiting = []
    for other in manifest["other_runs"]:
        receipt = ROOT / "runs" / other / "receipt.json"
        if not receipt.is_file() or not json.loads(receipt.read_text())["safe_to_delete"]:
            waiting.append(other)
    copied = bool(places) and not lost and not manifest["strays"] and manifest["volume_checked"]
    safe = copied and not manifest["gaps"]
    counts = {w: sum(w in g for g in places.values()) for w in ("laptop", "huggingface")}
    write_json(ROOT / "runs" / a.run / "receipt.json", {
        "run": a.run, "checked": now(), "sealed": manifest["sealed"], "safe_to_delete": safe, "all_copied": copied,
        "other_runs": manifest["other_runs"],
        "files": len(places), "verified": counts, "no_good_copy": lost, "gaps": manifest["gaps"],
        "strays": manifest["strays"], "huggingface": a.hf, "local": str(local),
    })
    shutil.copy2(local / MANIFEST, ROOT / "runs" / a.run / MANIFEST)
    index(a)
    print(f"{len(places)} files: {counts['laptop']} verified on this laptop, {counts['huggingface']} on Hugging Face")
    if safe and waiting:
        print(f"{a.run} IS SAVED, but DO NOT DELETE the machine: {', '.join(waiting)} on it is not saved yet.")
        return 1
    if copied and not safe:
        print("Everything that exists is copied, but the run is not complete. If that is expected, the machine can go "
              "with: tools/vast.py destroy <ID> --accept-incomplete --go")
    if safe:
        print(f"SAFE TO DELETE the pod copy of {a.run}, as of the seal at {manifest['sealed']}.")
        return 0
    print("DO NOT DELETE the pod or the volume yet.")
    return 1


def receive(a):
    m = re.fullmatch(r"([\w.-]+@[\w.-]+):(/.+)", a.source)
    dst = Path(a.store) / a.run
    ssh = ["ssh", "-p", str(a.port)] + (["-i", os.path.expanduser(a.key)] if a.key else [])
    ssh += ["-o", f"HostKeyAlias={a.alias}", "-o", "StrictHostKeyChecking=accept-new"] if a.alias else []
    host, src = (m[1], m[2].rstrip("/")) if m else (None, a.source.rstrip("/"))
    if Path(src).name != a.run:
        sys.exit(f"The folder {src} is not named {a.run}")

    # Seal again now, so anything written since the last seal is included.
    seal_cmd = ["python3", "-", "seal", src] + (["--volume", a.volume] if a.volume else [])
    if host:
        seal_cmd = ssh + [host, " ".join("'" + c.replace("'", "'\\''") + "'" for c in seal_cmd)]
    with open(__file__, "rb") as me:
        if subprocess.run(seal_cmd, stdin=me).returncode not in (0, 1):
            sys.exit("DO NOT DELETE. Could not seal the run on the pod.")

    dst.mkdir(parents=True, exist_ok=True)
    rsync = ["rsync", "-a", "--partial"] + (["-e", " ".join(ssh)] if host else [])
    prefix = f"{host}:{src}/" if host else f"{src}/"
    if subprocess.run(rsync + [prefix + MANIFEST, str(dst) + "/"]).returncode:
        sys.exit("DO NOT DELETE. Could not copy the file list.")
    files = json.loads((dst / MANIFEST).read_text())["files"]
    wanted = {r: f for r, f in files.items() if a.checkpoints or "/global_step_" not in r}
    need = sum(f["bytes"] for r, f in wanted.items()
               if not ((dst / r).is_file() and (dst / r).stat().st_size == f["bytes"]))
    free = shutil.disk_usage(dst).free
    if need + SPARE_BYTES > free:
        sys.exit(f"DO NOT DELETE. Need {gb(need)} plus {gb(SPARE_BYTES)} spare, only {gb(free)} free on this disk.")
    print(f"Copying {gb(need)}")
    if subprocess.run(rsync + ["--files-from=-", prefix, str(dst) + "/"],
                      input="".join(r + "\n" for r in sorted(wanted)), universal_newlines=True).returncode:
        print("Copy stopped early. Run the same command again to continue.")
    return check(a)


# ---------------------------------------------------------------- index

def index(a=None):
    out = ["# What exists for each AZR run", "",
           "Built by `python3 tools/azrdata.py index` from `runs/*/run.json` and `receipt.json`. Do not edit by hand.", ""]
    for d in sorted((ROOT / "runs").iterdir()):
        info = json.loads((d / "run.json").read_text()) if (d / "run.json").is_file() else {"title": d.name}
        out += [f"## {info['title']}", ""]
        if info.get("about"):
            out += [info["about"], ""]
        if info.get("items"):
            out += ["| What | Status | Where |", "|---|---|---|"]
            out += [f"| {i['what']} | {i['status']} | {i['where']} |" for i in info["items"]] + [""]
        if (d / "receipt.json").is_file():
            r = json.loads((d / "receipt.json").read_text())
            verdict = "safe to delete from the pod" if r["safe_to_delete"] else "**DO NOT DELETE from the pod**"
            out += [f"Last check {r['checked']}: {verdict}. {r['files']} files, {r['verified']['laptop']} verified "
                    f"in `{r['local']}`, {r['verified']['huggingface']} on Hugging Face ({r['huggingface'] or 'not used'}).", ""]
            out += [f"- Missing: {g}" for g in r["gaps"]] + ([""] if r["gaps"] else [])
    (ROOT / "INDEX.md").write_text("\n".join(out).rstrip() + "\n")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("run_dir")
    s.add_argument("--repo", required=True)
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--checkpoint-every", type=int, default=50)
    s.add_argument("--val-every", type=int, default=10)
    s.add_argument("--command", default="")
    s.add_argument("--setup", default="")
    s.add_argument("--seed", type=int)
    s = sub.add_parser("seal")
    s.add_argument("run_dir")
    s.add_argument("--volume")
    s = sub.add_parser("push")
    s.add_argument("run_dir")
    s.add_argument("--hf", required=True)
    s.add_argument("--final", action="store_true", help="training is over: include the last checkpoint and file list")
    s.add_argument("--every", type=int, default=0, help="seconds between uploads; 0 uploads once")
    for name in ("receive", "check"):
        s = sub.add_parser(name)
        s.add_argument("run")
        s.add_argument("--hf")
        s.add_argument("--store", default=str(ROOT / "store"))
        if name == "receive":
            s.add_argument("--from", dest="source", required=True)
            s.add_argument("--alias", help="name to remember the machine's SSH key under, as Vast reuses addresses")
            s.add_argument("--port", type=int, default=22)
            s.add_argument("--key", default="~/.ssh/id_ed25519_personal")
            s.add_argument("--volume", default="/workspace")
            s.add_argument("--checkpoints", action="store_true", help="also copy checkpoints to this laptop")
    sub.add_parser("index")
    for name in ("passed", "resume"):
        sub.add_parser(name).add_argument("run_dir")
    s = sub.add_parser("fork")
    s.add_argument("old")
    s.add_argument("new")
    s.add_argument("--step", type=int, required=True)
    s = sub.add_parser("compare")
    s.add_argument("first")
    s.add_argument("second")
    a = p.parse_args()
    sys.exit(globals()[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
