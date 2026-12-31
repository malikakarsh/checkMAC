"""Learn the patch codebook with k-means and tokenize the dataset.

Run: python training/sketch/build_vocab.py
"""
from pathlib import Path

import numpy as np
import torch

from tokenizer import PATCH_SIZE, encode

DATA_DIR = Path(__file__).parents[2] / "data" / "afhq"
VOCAB_SIZE = 2048      # WHY: 512 entries gave visibly blurrier reconstructions
KMEANS_STEPS = 20
SAMPLE_SIZE = 400_000  # WHY: a subset of the 3M patches is enough and much faster


def fit_codebook(patches):
    """Run k-means on flattened patches and return the cluster centroids."""
    patches = patches[torch.randperm(len(patches))[:SAMPLE_SIZE].to(patches.device)]
    codebook = patches[:VOCAB_SIZE].clone()
    for _ in range(KMEANS_STEPS):
        labels = torch.cat([torch.cdist(chunk, codebook).argmin(1) for chunk in patches.split(20_000)])
        sums = torch.zeros_like(codebook).index_add_(0, labels, patches)
        counts = torch.zeros(VOCAB_SIZE, device=patches.device).index_add_(
            0, labels, torch.ones(len(labels), device=patches.device))
        # WHY: an empty cluster has no mean, so restart it from a random patch
        restarts = patches[torch.randint(len(patches), (VOCAB_SIZE,), device=patches.device)]
        codebook = torch.where(counts[:, None] > 0, sums / counts.clamp(min=1)[:, None], restarts)
    return codebook


def main():
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images = {split: np.load(DATA_DIR / f"{split}_images.npy") for split in ("train", "val")}

    n, height, width = images["train"].shape
    patches = images["train"].reshape(n, height // PATCH_SIZE, PATCH_SIZE, width // PATCH_SIZE, PATCH_SIZE)
    patches = patches.transpose(0, 1, 3, 2, 4).reshape(-1, PATCH_SIZE**2)
    # WHY: fit on training images only, so validation stays independent
    codebook = fit_codebook(torch.from_numpy(patches).float().to(device))
    np.save(DATA_DIR / "codebook.npy", codebook.cpu().numpy().reshape(VOCAB_SIZE, PATCH_SIZE, PATCH_SIZE))

    for split, split_images in images.items():
        tokens = encode(split_images, codebook).cpu().numpy().astype(np.int16)
        np.save(DATA_DIR / f"{split}_tokens.npy", tokens)
        print(f"{split}: {tokens.shape[0]} images, {tokens.shape[1]} tokens each, "
              f"{len(np.unique(tokens))} of {VOCAB_SIZE} vocabulary entries used")


if __name__ == "__main__":
    main()
