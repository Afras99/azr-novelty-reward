#!/usr/bin/env python3
"""Keep every AZR run: snapshot it, list it, copy it off the pod, and prove the copies are right.

On the pod (run_saved.sh calls these):
  start RUN_DIR --repo DIR --steps N     save code, packages, GPU and seed pools before training
  seal  RUN_DIR [--volume /workspace]    hash every file, and report gaps and files left outside
  push  RUN_DIR --hf USER/REPO           upload to a private Hugging Face dataset repo
  passed RUN_DIR                         did this run finish with nothing missing

On the Mac:
  receive RUN --from root@IP:/workspace/runs/RUN --port P [--hf USER/REPO] [--checkpoints]
  check   RUN [--hf USER/REPO]           re-hash the copies; says SAFE or DO NOT DELETE
  index                                  rebuild INDEX.md
  compare RUN_DIR RUN_DIR                what differs: setup, seed, code, settings, packages, GPU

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
from pathlib import Path

# `receive` runs this file on the pod through stdin, where __file__ does not exist.
# AZR_DATA is the private azr-experiment-data folder, where receipts and copies go.
ROOT = Path(os.environ.get("AZR_DATA") or Path(globals().get("__file__", "./x/x")).resolve().parent.parent)
MANIFEST = "MANIFEST.json"
KINDS = [f"{role}_code_{t}" for t in "iof" for role in ("gen", "pred")]
OUTPUT_NAME = re.compile(r"step(\d+)\.(.+)\.(\d{8}T\d{6})\.(\d+)\.jsonl\.gz$")
SPARE_BYTES = 5 * 1024 ** 3
# Reinstallable or shared, so not worth reporting as "only on the pod".
SKIP_ON_VOLUME = {"miniconda3", "hf_cache", ".hf_home", ".uv", "__pycache__", ".git", ".cache", "node_modules", "lost+found"}
SKIP_FILES = {".env", "env.sh", "miniconda.sh", ".DS_Store"}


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
    for name, cmd in {"pip_freeze.txt": [sys.executable, "-m", "pip", "freeze"], "gpu.txt": ["nvidia-smi"]}.items():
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
    })
    print(f"Snapshot saved to {snap}")


def copy_seeds(repo, dst):
    # Training rewrites these files in place, so the starting versions exist only if copied now.
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted((repo / "data").glob("0.5b_coder_*seed_io.jsonl")):
        shutil.copy2(p, dst / p.name)


def run_files(run, sealed):
    """Files that belong to the saved run. Rolling checkpoints are skipped when a permanent _copy exists,
    and always while training is still going, because the trainer deletes them."""
    out = []
    for p in sorted(run.rglob("*")):
        rel = p.relative_to(run)
        if not p.is_file() or p.is_symlink() or p.name.endswith(".tmp") or str(rel) == MANIFEST:
            continue
        skip = False
        for part_i, part in enumerate(rel.parts):
            if "_copy.tmp." in part:
                skip = True
            if re.fullmatch(r"global_step_\d+", part):
                permanent = run.joinpath(*rel.parts[:part_i], part + "_copy")
                skip = skip or not sealed or permanent.is_dir()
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
        bad = [s for s in range(1, exp["steps"]) if best.get((s, kind), 0) < exp["samples_per_step"]]
        if bad:
            gaps.append(f"raw outputs for {kind}: {len(bad)} steps missing or short (first {bad[:5]})")
    vals = [s for s in range(0, exp["steps"] + 1, exp["val_every"]) if (s, "val") not in best]
    if vals:
        gaps.append(f"validation outputs missing at steps {vals}")
    try:
        logged = {json.loads(x)["step"] for x in (run / "outputs/metrics.jsonl").read_text().splitlines()}
    except (OSError, ValueError, KeyError) as e:
        logged = set()
        gaps.append(f"metrics.jsonl cannot be read: {e}")
    lost = [s for s in range(1, exp["steps"]) if s not in logged]
    if lost:
        gaps.append(f"metrics missing for {len(lost)} steps (first {lost[:5]})")
    if (run / "outputs/HEALTH_STOP").is_file():
        gaps.append("stopped by the health check: " + (run / "outputs/HEALTH_STOP").read_text().strip())
    want = sorted(set(range(exp["checkpoint_every"], exp["steps"] + 1, exp["checkpoint_every"])) | {exp["steps"]})
    for s in want:
        ok = any(list(d.rglob("model_*.pt")) and list(d.rglob("optim_*.pt"))
                 for n in (f"global_step_{s}_copy", f"global_step_{s}") for d in run.glob(f"checkpoints/**/{n}"))
        if not ok:
            gaps.append(f"checkpoint missing at step {s}")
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
    x, y = facts(Path(a.first)), facts(Path(a.second))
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
        sealed = (run / MANIFEST).is_file()
        names = run_files(run, sealed) + ([MANIFEST] if sealed else [])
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
    unsafe_runs = []
    for other in manifest["other_runs"]:
        receipt = ROOT / "runs" / other / "receipt.json"
        if not receipt.is_file() or not json.loads(receipt.read_text())["safe_to_delete"]:
            unsafe_runs.append(other)
            print(f"OTHER RUN ON THE SAME VOLUME, NOT SAFE YET: {other}")
    safe = (bool(places) and not lost and not manifest["gaps"] and not manifest["strays"] and not unsafe_runs
            and manifest["volume_checked"])
    counts = {w: sum(w in g for g in places.values()) for w in ("laptop", "huggingface")}
    write_json(ROOT / "runs" / a.run / "receipt.json", {
        "run": a.run, "checked": now(), "sealed": manifest["sealed"], "safe_to_delete": safe,
        "files": len(places), "verified": counts, "no_good_copy": lost, "gaps": manifest["gaps"],
        "strays": manifest["strays"], "huggingface": a.hf, "local": str(local),
    })
    shutil.copy2(local / MANIFEST, ROOT / "runs" / a.run / MANIFEST)
    index(a)
    print(f"{len(places)} files: {counts['laptop']} verified on this laptop, {counts['huggingface']} on Hugging Face")
    if safe:
        print(f"SAFE TO DELETE the pod copy of {a.run}, as of the seal at {manifest['sealed']}.")
        return 0
    print("DO NOT DELETE the pod or the volume yet.")
    return 1


def receive(a):
    m = re.fullmatch(r"([\w.-]+@[\w.-]+):(/.+)", a.source)
    dst = Path(a.store) / a.run
    ssh = ["ssh", "-p", str(a.port)] + (["-i", os.path.expanduser(a.key)] if a.key else [])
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
    skip = [] if a.checkpoints else ["--exclude=global_step_*"]
    rolling = {"/".join(r.split("/")[:i + 1]) for r in files for i, part in enumerate(r.split("/"))
               if re.fullmatch(r"global_step_\d+_copy", part)}
    skip += [f"--exclude=/{r[:-len('_copy')]}" for r in sorted(rolling)]
    if subprocess.run(rsync + skip + [prefix, str(dst) + "/"]).returncode:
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
    s.add_argument("--every", type=int, default=0, help="seconds between uploads; 0 uploads once")
    for name in ("receive", "check"):
        s = sub.add_parser(name)
        s.add_argument("run")
        s.add_argument("--hf")
        s.add_argument("--store", default=str(ROOT / "store"))
        if name == "receive":
            s.add_argument("--from", dest="source", required=True)
            s.add_argument("--port", type=int, default=22)
            s.add_argument("--key", default="~/.ssh/id_ed25519_personal")
            s.add_argument("--volume", default="/workspace")
            s.add_argument("--checkpoints", action="store_true", help="also copy checkpoints to this laptop")
    sub.add_parser("index")
    s = sub.add_parser("passed")
    s.add_argument("run_dir")
    s = sub.add_parser("compare")
    s.add_argument("first")
    s.add_argument("second")
    a = p.parse_args()
    sys.exit(globals()[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
