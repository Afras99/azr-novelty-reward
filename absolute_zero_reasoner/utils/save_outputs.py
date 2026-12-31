"""Save every raw model output of a run to trainer.rollout_data_dir.

One gzipped JSONL file per generation call, one line per sample, with the exact token ids.
A save that fails stops training on purpose: a run without its raw outputs has to be repeated.
"""
import gzip
import json
import os
import time
from pathlib import Path


class OutputSaver:
    def __init__(self, out_dir, tokenizer, config=None):
        if not out_dir:
            raise ValueError("trainer.rollout_data_dir is not set, so raw outputs would be lost")
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        # One id per launch, so a resumed run never overwrites files from before the crash.
        self.launch = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self.calls = {}
        self.step = 0
        if config is not None:
            self._write(self.dir / f"config.{self.launch}.json", json.dumps(config, indent=1, default=str).encode())

    @staticmethod
    def _write(path, data):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def metrics(self, step, metrics):
        row = {"step": step, "launch": self.launch}
        row.update({k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()})
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def save(self, kind, step, batch, rewards=None, entropy=None):
        """kind is the task type, e.g. gen_code_i. rewards and entropy are one value per sample."""
        prompts, responses = batch.batch["prompts"].cpu(), batch.batch["responses"].cpu()
        mask = batch.batch["attention_mask"].cpu().bool()
        p_len, r_max = prompts.shape[-1], responses.shape[-1]
        extra = batch.non_tensor_batch
        lines = []
        for i in range(len(responses)):
            r_mask = mask[i, p_len:]
            n = int(r_mask.sum())
            ids = responses[i][r_mask].tolist()
            row = {
                "step": step, "kind": kind, "i": i,
                "uid": str(extra["uid"][i]) if "uid" in extra else None,
                "data_source": str(extra["data_source"][i]) if "data_source" in extra else None,
                "n_tokens": n, "hit_limit": n == r_max,
                "reward": None if rewards is None else float(rewards[i]),
                "entropy": None if entropy is None else float(entropy[i]),
                "prompt": self.tokenizer.decode(prompts[i][mask[i, :p_len]].tolist(), skip_special_tokens=False),
                "response": self.tokenizer.decode(ids, skip_special_tokens=False),
                "response_ids": ids,
            }
            lines.append(json.dumps(row))
        call = self.calls.get((step, kind), 0)
        self.calls[(step, kind)] = call + 1
        name = f"step{step:05d}.{kind}.{self.launch}.{call}.jsonl.gz"
        self._write(self.dir / name, gzip.compress(("\n".join(lines) + "\n").encode(), 5))
