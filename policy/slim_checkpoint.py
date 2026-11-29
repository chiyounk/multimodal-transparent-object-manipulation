"""
Replaces training checkpoints of finished runs by their evaluation-only copies: the config, the pickles and the EMA
weights. The raw weights and the optimizer state (three quarters of the file) are left out. policy/eval.py and the
other scripts that load a checkpoint evaluate the EMA weights when they are present, so a finished run is evaluated
from the copy as from the full file; training cannot be resumed from it.

  python policy/slim_checkpoint.py CKPT [CKPT ...] [--dry]

Per file: the copy is written next to it, read back and compared with the source (every EMA tensor equal, config and
pickles equal), and only then takes the place of the file. A file that holds the EMA weights only is left as it is; a
file without EMA weights is left as it is and named. --dry reports without writing.
"""
import os
import sys

import dill
import torch


def load(path, mmap):
    try:
        return torch.load(path, pickle_module=dill, weights_only=False, map_location="cpu", mmap=mmap)
    except Exception:
        if not mmap:
            raise
        return torch.load(path, pickle_module=dill, weights_only=False, map_location="cpu")


def slim(path, dry=False):
    size = os.path.getsize(path)
    src = load(path, mmap=True)
    sd = src["state_dicts"]
    if "ema_model" not in sd:
        return f"KEPT (no EMA weights): {path}"
    if list(sd) == ["ema_model"]:
        return f"already evaluation-only: {path} ({size / 1e9:.2f} GB)"
    if dry:
        return f"would replace: {path} ({size / 1e9:.2f} GB; keys {list(sd)})"
    tmp = path + ".slim.tmp"
    torch.save({"cfg": src["cfg"], "state_dicts": {"ema_model": sd["ema_model"]}, "pickles": src["pickles"]},
               open(tmp, "wb"), pickle_module=dill)
    out = load(tmp, mmap=False)
    a, b = sd["ema_model"], out["state_dicts"]["ema_model"]
    ok = (list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a) and out["cfg"] == src["cfg"]
          and out["pickles"] == src["pickles"] and list(out["state_dicts"]) == ["ema_model"])
    if not ok:
        os.remove(tmp)
        return f"FAILED the comparison, kept as it was: {path}"
    del src, sd, a
    os.replace(tmp, path)
    return f"replaced: {path} ({size / 1e9:.2f} -> {os.path.getsize(path) / 1e9:.2f} GB, {len(b)} EMA tensors equal)"


if __name__ == "__main__":
    torch.set_num_threads(1)
    args = [a for a in sys.argv[1:] if a != "--dry"]
    for p in args:
        print(slim(p, dry="--dry" in sys.argv), flush=True)
