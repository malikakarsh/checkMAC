"""Cut a cat picture into small square stickers."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).parents[2] / "data" / "afhq"
STICKER = 4    # each sticker is 4 dots wide and 4 dots tall


def cut(picture):
    """Go left to right, top to bottom, and collect every sticker."""
    stickers = []
    for top in range(0, picture.shape[0], STICKER):
        for left in range(0, picture.shape[1], STICKER):
            sticker = picture[top:top+STICKER, left:left+STICKER]   # the 4 x 4 piece whose corner is at (top, left)
            stickers.append(sticker)
    return stickers


def closest(sticker, box):
    """Return the number of the sticker in the box that looks most like this one."""
    best_number, best_score = None, float("inf")
    for number, candidate in enumerate(box):
        gap = sticker.astype(float) - candidate   # WHY float: picture dots cannot hold negative numbers
        score = (gap**2).sum()   # square every gap, then add them all up into one number
        if score < best_score:
            best_number, best_score = number, score
    return best_number


if __name__ == "__main__":
    # A tiny box with three stickers: 0 is black, 1 is white, 2 is black on the left and white on the right.
    black = np.zeros((4, 4))
    white = np.full((4, 4), 255)
    half = np.hstack([black[:, :2], white[:, :2]])
    box = [black, white, half]

    # Three stickers that are close to those, but not exactly the same.
    tests = [white - 30, half * 0.8 + 20, black + 40]
    got = [closest(t, box) for t in tests]
    print("got:     ", got)
    print("expected:", [1, 2, 0])
    print("CORRECT!" if got == [1, 2, 0] else "Not yet.")
