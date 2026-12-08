"""Val loss of several checkpoints on ONE val.bin, over every character (no random batches).

Used to compare the 1-month model (2017-01) and the 3-month model (2017-01..03) fairly: both on the 1-month
val.bin, which holds the same held-out 2017-01 games for both runs (none of them were trained on).

Usage (from chess/):
    python val_compare.py data/val.bin runs/chess-50m-12h/ckpt_h12.pt runs/chess-50m-3m-lr3e-4/ckpt_h12.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # play.py (load_model)
from play import load_model  # noqa: E402

BATCH_SIZE = 16


def windows(tokens, block_size):
    """Non-overlapping (input, target) windows covering the whole array; the tail shorter than a block is dropped."""
    count = (len(tokens) - 1) // block_size
    for index in range(count):
        start = index * block_size
        chunk = tokens[start : start + block_size + 1]
        yield chunk[:-1], chunk[1:]


@torch.no_grad()
def mean_loss(model, tokens, device):
    block = model.config.block_size
    total, batches = 0.0, 0
    pairs = list(windows(tokens, block))
    for start in range(0, len(pairs), BATCH_SIZE):
        part = pairs[start : start + BATCH_SIZE]
        inputs = torch.from_numpy(np.stack([p[0] for p in part]).astype(np.int64)).to(device)
        targets = torch.from_numpy(np.stack([p[1] for p in part]).astype(np.int64)).to(device)
        with torch.amp.autocast(device, dtype=torch.bfloat16):
            _, loss = model(inputs, targets)
        total += loss.item() * len(part)
        batches += len(part)
    return total / batches, batches * block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("val_bin", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    missing = [str(p) for p in [args.val_bin, *args.checkpoints] if not p.exists()]
    if missing:
        parser.error(f"not found: {', '.join(missing)}")

    tokens = np.fromfile(args.val_bin, dtype=np.uint16)
    rows = []
    for path in args.checkpoints:
        model, _, state = load_model(path, args.device)
        loss, chars = mean_loss(model, tokens, args.device)
        rows.append({"checkpoint": str(path), "val_bin": str(args.val_bin), "chars": chars,
                     "val_loss": round(loss, 4), "train_val_loss": state.get("val_loss")})
        print(json.dumps(rows[-1]), flush=True)
        del model
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
