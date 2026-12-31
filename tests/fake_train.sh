#!/bin/bash
# Stands in for the AZR launch script: writes the files a real run writes, small. CRASH_AT stops it once.
for a in "$@"; do case $a in
  trainer.default_local_dir=*) echo "$*" > "$(dirname "${a#*=}")/logs/args.txt";; esac; case $a in
  trainer.default_local_dir=*) CK=${a#*=};; trainer.rollout_data_dir=*) OUT=${a#*=};;
  trainer.total_training_steps=*) N=${a#*=};; esac; done
echo "wandb: View run at https://wandb.ai/x/azr/runs/abcd1234"
exec python3 - "$CK/sub" "$OUT" "$N" <<'P'
import gzip, json, os, shutil, sys, time
from pathlib import Path
ck, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ck.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
latest = ck / "latest_checkpointed_iteration.txt"
first = int(latest.read_text()) + 1 if latest.exists() else 1
flag = ck.parent.parent / "crashed"
launch = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
(out / f"config.{launch}.json").write_text("{}")
def save(kind, s):
    with gzip.open(out / f"step{s:05d}.{kind}.{launch}.0.jsonl.gz", "wt") as f:
        for i in range(64): f.write(json.dumps({"response_ids": [s, i]}) + "\n")
def ckpt(s):
    for old in ck.glob("global_step_*"):
        if not old.name.endswith("_copy"): shutil.rmtree(old)
    d = ck / f"global_step_{s}" / "actor"; d.mkdir(parents=True)
    for x in ("model", "optim"): (d / f"{x}_world_size_1_rank_0.pt").write_bytes(os.urandom(100000))
    (ck / "datasets").mkdir(exist_ok=True); (ck / "datasets/datasets.pkl").write_bytes(b"pool")
    latest.write_text(str(s))
    if s % 50 == 0: shutil.copytree(d.parent, ck / f"global_step_{s}_copy")
if first == 1: save("val", 0)
for s in range(first, n):
    if s == int(os.environ.get("HEALTH_AT", -1)):
        (out / "HEALTH_STOP").write_text("sampling gap"); sys.exit(1)
    if s == int(os.environ.get("CRASH_AT", -1)) and not flag.exists():
        flag.write_text("x"); sys.exit("CUDA out of memory")
    for t in "iof":
        for r in ("gen", "pred"): save(f"{r}_code_{t}", s)
    with open(out / "metrics.jsonl", "a") as f: f.write(json.dumps({"step": s}) + "\n")
    if s % 10 == 0: save("val", s); ckpt(s)
save("val", n); ckpt(n)
P
