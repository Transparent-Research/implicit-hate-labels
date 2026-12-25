"""Frozen-encoder sentence embeddings (masked mean pooling), cached to outputs/ by model and text set.

The cache key is the model and the text list, not max_length: the first call for a text list fixes its
embeddings, and a later call with another max_length reads them back unchanged."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from ihl.device import autocast_dtype, pick_device

CACHE = Path(__file__).resolve().parents[2] / "outputs" / "embeddings"


def embed(texts: list[str], model_name: str = "answerdotai/ModernBERT-large", batch_size: int = 64,
          max_length: int = 512) -> np.ndarray:
    key = hashlib.sha256(("\x00".join(texts) + model_name).encode()).hexdigest()[:16]
    path = CACHE / f"{model_name.replace('/', '__')}-{key}.npy"
    if path.exists():
        return np.load(path)

    from transformers import AutoModel, AutoTokenizer

    device = pick_device()
    dtype = autocast_dtype(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    # longest first, so each batch pads little; restore order at the end
    order = np.argsort([-len(t) for t in texts])
    chunks = []
    with torch.no_grad(), torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            batch = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt").to(device)
            h = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            chunks.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
    out = np.empty((len(texts), chunks[0].shape[1]), dtype=np.float32)
    out[order] = np.concatenate(chunks)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out
