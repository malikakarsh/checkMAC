"""Build the dictionary of squares, then write every cat as a list of numbers.

Run: python training/sketch/make_dictionary.py
"""
from pathlib import Path

import numpy as np
import torch

from stickers import STICKER, closest, cut

DATA = Path(__file__).parents[2] / "data" / "afhq"
WORDS = 2048       # WHY 2048: 512 looked blurrier in a test; many more would make guessing harder
ROUNDS = 20
SAMPLE = 400_000   # WHY a sample: enough squares to find the typical ones, and much faster than all 3 million


def closest_all(squares, box):
    """The same job as closest() in stickers.py, but for many squares at once on the GPU."""
    return torch.cat([torch.cdist(part, box).argmin(1) for part in squares.split(20_000)])


def build(squares):
    """Sort squares into piles of look-alikes. The average of each pile becomes one dictionary square."""
    squares = squares[torch.randperm(len(squares))[:SAMPLE].to(squares.device)]
    box = squares[:WORDS].clone()
    for _ in range(ROUNDS):
        pile = closest_all(squares, box)
        total = torch.zeros_like(box).index_add_(0, pile, squares)
        count = torch.zeros(WORDS, device=box.device).index_add_(0, pile, torch.ones(len(pile), device=box.device))
        spare = squares[torch.randint(len(squares), (WORDS,), device=box.device)]
        box = torch.where(count[:, None] > 0, total / count.clamp(min=1)[:, None], spare)   # an empty pile starts again
    return box


def rebuild(numbers, box):
    """Turn one cat's list of numbers back into a picture."""
    side = int(len(numbers) ** 0.5)
    squares = box[numbers].reshape(side, side, STICKER, STICKER)
    return squares.transpose(0, 2, 1, 3).reshape(side * STICKER, side * STICKER)


def main():
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    box = None
    for split in ("train", "val"):
        pictures = np.load(DATA / f"{split}_pictures.npy")
        squares = np.stack([s for p in pictures for s in cut(p)])
        flat = torch.from_numpy(squares.reshape(len(squares), -1)).float().to(device)
        if box is None:   # WHY only train: val cats are kept aside for a fair test later
            box = build(flat)
            np.save(DATA / "dictionary.npy", box.cpu().numpy().reshape(WORDS, STICKER, STICKER))
        numbers = closest_all(flat, box).cpu().numpy().astype(np.int16).reshape(len(pictures), -1)
        np.save(DATA / f"{split}_numbers.npy", numbers)
        print(split, numbers.shape, "different squares used:", len(np.unique(numbers)))

        dictionary = np.load(DATA / "dictionary.npy")
        sample = range(0, len(squares), len(squares) // 100)
        same = sum(closest(squares[i], dictionary) == numbers.reshape(-1)[i] for i in sample)
        print("  agrees with closest():", same, "of", len(sample))


if __name__ == "__main__":
    main()
