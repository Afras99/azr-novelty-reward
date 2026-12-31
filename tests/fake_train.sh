#!/bin/bash
# Stands in for the AZR launch script: writes the files a real run writes, small. CRASH_AT stops it once.
for a in "$@"; do case $a in
  trainer.default_local_dir=*) echo "$*" > "$(dirname "${a#*=}")/logs/args.txt";; esac; case $a in
  trainer.default_local_dir=*) CK=${a#*=};; trainer.rollout_data_dir=*) OUT=${a#*=};;
  trainer.total_training_steps=*) N=${a#*=};; esac; done
echo "wandb: View run at https://wandb.ai/x/azr/runs/abcd1234"
exec python3 - "$CK/sub" "$OUT" "$N" <<'P'
import gzip, json, os, shutil, sys, time, zipfile
from pathlib import Path
ck, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ck.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
latest = ck / "latest_checkpointed_iteration.txt"
first = 1
if latest.exists() and (ck / f"global_step_{latest.read_text()}").is_dir():  # verl: else silently from scratch
    first = int(latest.read_text()) + 1
print("starting at", first)
once = lambda name, s: s == int(os.environ.get(name, -1)) and not flag.exists() and flag.write_text("x")
flag = ck.parent.parent / "crashed"
launch = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
(out / f"config.{launch}.json").write_text("{}")
def save(kind, s):
    with gzip.open(out / f"step{s:05d}.{kind}.{launch}.0.jsonl.gz", "wt") as f:
        for i in range(64): f.write(json.dumps({"response_ids": [s, i]}) + "\n")
def ckpt(s):
    (ck / "datasets").mkdir(exist_ok=True); (ck / "datasets/datasets.pkl").write_bytes(b"pool")
    mine = sorted((p for p in ck.glob("global_step_*") if not p.name.endswith("_copy")), key=lambda p: int(p.name[12:]))
    for old in mine[:-1]: shutil.rmtree(old)  # keeps the last whole one while writing the next
    d = ck / f"global_step_{s}" / "actor"; d.mkdir(parents=True)
    cut = once("CRASH_SAVING", s) or s == int(os.environ.get("NEVER_SAVES", -1))
    for x in ("model", "optim"):
        f = d / f"{x}_world_size_1_rank_0.pt"
        with zipfile.ZipFile(f, "w") as z: z.writestr("data", os.urandom(100000))
        if cut and x == "optim": f.write_bytes(f.read_bytes()[:50000]); sys.exit("No space left on device")
    for f in (d / "extra_state_world_size_1_rank_0.pt", d.parent / "data.pt"):
        with zipfile.ZipFile(f, "w") as z: z.writestr("data", b"x")
    latest.write_text(str(s))
    if s % 50 == 0: shutil.copytree(d.parent, ck / f"global_step_{s}_copy")
if first == 1: save("val", 0)
for s in range(first, n):
    if s == int(os.environ.get("HEALTH_AT", -1)):
        (out / "HEALTH_STOP").write_text("sampling gap"); sys.exit(1)
    if once("CRASH_AT", s): sys.exit("CUDA out of memory")
    if once("HANG_AT", s): time.sleep(600)
    for t in "iof":
        for r in ("gen", "pred"): save(f"{r}_code_{t}", s)
    with open(out / "metrics.jsonl", "a") as f: f.write(json.dumps({"step": s, "gen_code_i/sampling_gap": float(os.environ.get("GAP", 0))}) + "\n")
    if s % 10 == 0: save("val", s); ckpt(s)
save("val", n); ckpt(n)
P
