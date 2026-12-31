# Running on Vast.ai

`tools/vast.py` does everything from the Mac. Nothing is billed before `rent --go`, and billing goes on until
`destroy --go`. A **stopped** machine still bills for its disk.

## Once

```bash
uv tool install vastai==1.15.1        # the official CLI; or: pip install vastai==1.15.1
cp .env.example .env                  # skip if you already have a .env, and add the two lines to it
chmod 600 .env                        # then put your keys in it with an editor
python3 tools/vast.py check           # tests both keys, shows credit and anything running
```

Create the key on the Keys page of the Vast console. If you restrict it, it needs `instance_read`,
`instance_write`, `user_read` and `misc`. Leave `billing_write` out. To keep it outside
the repo folder, leave it out of `.env` and run `python3 tools/vast.py login`. On the same page add your public SSH key, the `.pub` of `~/.ssh/id_ed25519_personal`, **before** renting: Vast
puts it on the machine when it is created. For another key, set `AZR_SSH_KEY`.

## Each run

1. Add the run to `EXPERIMENTS.md`, commit, push. The machine only gets pushed commits.
2. Rent, after Afras agrees to the price:

```bash
python3 tools/vast.py offers
python3 tools/vast.py rent <OFFER> --go
python3 tools/vast.py check                       # wait for "running"
python3 tools/vast.py setup <ID>                  # a few minutes, ends with SETUP_OK
python3 tools/vast.py smoke <ID> --setup fix      # two real steps; a full run refuses to start without it
python3 tools/vast.py log <ID> smoke_fix_<commit>
python3 tools/vast.py train <ID> fix_s1 --setup fix --seed 1 --steps 200
python3 tools/vast.py log <ID> fix_s1
```

Seeds can run at the same time on separate machines. Each machine needs its own `setup` and `smoke`.

3. Save, then delete:

```bash
python3 tools/vast.py receive <ID> fix_s1 --checkpoints --store /Volumes/<drive>/azr
python3 tools/vast.py destroy <ID> --go
```

`receive` hashes every file on both sides and must print `SAFE TO DELETE`. `destroy` refuses if a run is still
training, was never received, or changed since.

**A 200-step run has about 24 GB of checkpoints.** Use `--store` for an external drive, or `--hf <user>/<repo>` for
a private Hugging Face dataset, and leave out `--checkpoints` if this disk is small. A free Hugging Face account holds
100 GB of private data, about four runs. Decide which before renting. For Hugging Face, put `HF_TOKEN` in
`.env` and give `--hf` to both `train` and `receive`. The token is sent to the rented machine for uploading, and that
machine's owner could read it, so use a fine-grained token limited to that one dataset. The Vast key is never sent.

Same command, same run name, resumes after a crash, or retries an upload that did not finish. Nothing tells you when a
run ends or stops, and the machine bills until you delete it, so look at `log` now and then.

A run that was stopped or failed never becomes `SAFE TO DELETE`. Once `receive` says everything is copied, use
`destroy <ID> --accept-incomplete --go`. `destroy` always hashes the copies again first.

Raw outputs, metrics and logs are kept even without W&B, which
is off unless `WANDB_API_KEY` is set on the machine. A W&B key in `.env` is not sent.

## What has and has not been tried

- Environment steps, memory settings, training, checkpoint reload: ran on a Vast A100 on 31 December 2026.
- `tools/vast.py`: tested against the real CLI with a stand-in server, and with stand-ins for ssh. **Not yet used
  with a real account.**
- Seeds, the sampling check and the smoke gate: tested on CPU. The first smoke run is their first GPU test.
- The 31 December machine came from Vast's PyTorch template with CUDA 12.4. `IMAGE` in `tools/vast.py` is the
  matching public image, not confirmed to be the identical build.
