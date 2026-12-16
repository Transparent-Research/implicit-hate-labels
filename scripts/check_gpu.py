"""Smoke test: which device experiments will use, and whether a ModernBERT forward pass runs on it.

    python scripts/check_gpu.py            # tiny matmul only
    python scripts/check_gpu.py --encoder  # also downloads ModernBERT-base and embeds two sentences
"""

import argparse
import time

import torch

from ihl.device import autocast_dtype, describe, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    print(describe(device), "autocast:", autocast_dtype(device))

    x = torch.randn(4096, 4096, device=device)
    t = time.perf_counter()
    for _ in range(10):
        y = x @ x
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"10 matmuls of 4096^2: {time.perf_counter() - t:.3f}s", float(y[0, 0]) == float(y[0, 0]))

    if args.encoder:
        from transformers import AutoModel, AutoTokenizer

        name = "answerdotai/ModernBERT-base"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device).eval()
        batch = tok(["a neutral sentence", "another one"], padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=autocast_dtype(device) or torch.float32,
                                             enabled=autocast_dtype(device) is not None):
            out = model(**batch).last_hidden_state
        print("ModernBERT-base output", tuple(out.shape), out.dtype, out.device)


if __name__ == "__main__":
    main()
