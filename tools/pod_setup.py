#!/usr/bin/env python3
"""Build the AZR environment on a rented GPU machine. `tools/vast.py setup` runs this; it takes a few minutes.

  python3 tools/pod_setup.py        run from the repo; creates /workspace/env (Python 3.10)

Versions come from azr_env.yml. The same steps ran on a Vast A100 with the CUDA 12.4 image on 31 Dec 2026.
"""
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV = "/workspace/env"
PY = ENV + "/bin/python"
# The image's own Python settings would leak into ours.
for k in ("PYTHONPATH", "MPLBACKEND", "UV_SYSTEM_PYTHON", "VIRTUAL_ENV"):
    os.environ.pop(k, None)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(["bash", "-c", "set -eo pipefail; " + cmd], check=True, cwd=REPO)


def requirements(env_yml):
    """The pip section of azr_env.yml, minus what has to be built or pinned differently."""
    req, on = [], False
    for line in env_yml.splitlines():
        s = line.strip()
        if s == "- pip:":
            on = True
            continue
        if not on or not s.startswith("- "):
            continue
        p = s[2:].strip()
        if " @ " in p or re.match(r"(flash-attn|flash_attn|flashinfer|-|tenacity|joblib|threadpoolctl"
                                  r"|(setuptools|wheel|packaging|psutil|ninja)\b)", p.lower()):
            continue
        req.append(p)
    return req + ["joblib", "threadpoolctl", "tenacity<9", "setuptools<81", "wheel", "ninja", "packaging", "psutil"]


def main():
    sh("nvidia-smi; df -h /workspace; free -g")
    if not (shutil.which("rsync") and shutil.which("tmux")):
        sh("apt-get update -qq && apt-get install -y -qq rsync tmux")
    sh("pip install -q uv")
    if not os.path.exists(PY):
        sh(f"uv venv --python 3.10 {ENV}")
    Path("/tmp/azr_req.txt").write_text("\n".join(requirements((REPO / "azr_env.yml").read_text())) + "\n")
    sh(f"uv pip install --python {PY} --no-deps -r /tmp/azr_req.txt")
    nvcc = shutil.which("nvcc") or (glob.glob("/usr/local/cuda*/bin/nvcc") + [None])[0]
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout if nvcc else ""
    if "release 12." not in version:
        raise SystemExit(f"flash-attn needs a CUDA 12 compiler. Found: {nvcc} {version}")
    cuda = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    sh(f"CUDA_HOME={cuda} PATH={ENV}/bin:{cuda}/bin:$PATH MAX_JOBS=10 uv pip install --python {PY} "
       "--no-deps --no-build-isolation --no-binary flash-attn flash-attn==2.7.4.post1")
    sh(f"{PY} -c 'import torch, vllm, flash_attn, verl; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name())'")
    sh(f"{PY} -m absolute_zero_reasoner.data_construction.process_code_reasoning_data")
    sh("test -f data/code_reason/test_answer.parquet")
    print("SETUP_OK", flush=True)


if __name__ == "__main__":
    main()
