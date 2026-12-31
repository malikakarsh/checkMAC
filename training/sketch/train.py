"""Train the student. Run: python training/sketch/train.py --minutes 20"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from game import make_round
from make_dictionary import DATA, closest_all, rebuild
from model import START, WORDS, Student

BATCH = 32
TOP_SPEED = 6e-4     # how much the student adjusts after each round (the learning rate)


def as_numbers(pictures, box, device):
    """The same cut-and-match as before, done quickly for many pictures."""
    n = len(pictures)
    squares = torch.from_numpy(pictures.copy()).to(device).float().view(n, 24, 4, 24, 4).transpose(2, 3)
    return closest_all(squares.reshape(-1, 16), box).view(n, -1)


def add_start(cats):
    return torch.cat([torch.full((len(cats), 1), START, device=cats.device), cats], 1)


def wrongness(student, cats):
    """How surprised the student is by the right answers. Lower is better (this is the loss)."""
    sees, answers = make_round(add_start(cats).T)   # WHY .T: make_round cuts along the list, not across cats
    return F.cross_entropy(student(sees.T).reshape(-1, WORDS), answers.T.reshape(-1))


def test(student, cats):
    """Wrongness on cats the student never trained on."""
    student.eval()
    with torch.no_grad():
        total = sum(wrongness(student, part).item() * len(part) for part in cats.split(50))
    student.train()
    return total / len(cats)


def save_drawings(student, box, device, path):
    cats = [rebuild(c, box) for c in student.draw(8, device).cpu().numpy()]
    sheet = np.vstack([np.hstack(cats[:4]), np.hstack(cats[4:])]).clip(0, 255).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.BICUBIC).save(path)
    student.train()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--minutes", type=float, default=20)
    args.add_argument("--check-every", type=int, default=250)
    args.add_argument("--name", default="cats")
    args = args.parse_args()

    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = DATA / args.name
    out.mkdir(exist_ok=True)

    box = np.load(DATA / "dictionary.npy")
    flat_box = torch.from_numpy(box.reshape(WORDS, -1)).to(device)
    pictures = np.load(DATA / "train_pictures.npy")
    # WHY mirrored too: a cat facing the other way is a free extra example
    train = torch.cat([as_numbers(p, flat_box, device) for p in (pictures, pictures[:, :, ::-1])])
    val = as_numbers(np.load(DATA / "val_pictures.npy"), flat_box, device)

    student = Student().to(device)
    print("practice cats:", len(train), "| knobs:", sum(p.numel() for p in student.parameters()), flush=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=TOP_SPEED, betas=(0.9, 0.95), weight_decay=0.05)

    begin, step, best = time.time(), 0, float("inf")
    while True:
        done = (time.time() - begin) / (args.minutes * 60)
        if step % args.check_every == 0 or done >= 1:
            score = test(student, val)
            print(f"step {step:6d} | {done:4.0%} | wrongness on new cats {score:.3f}", flush=True)
            if score < best:
                best = score
                torch.save(student.state_dict(), out / "best.pt")
            if step % (args.check_every * 4) == 0:
                save_drawings(student, box, device, out / f"step_{step:06d}.png")
        if done >= 1:
            break
        speed = TOP_SPEED * min(1, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
        for group in optimizer.param_groups:
            group["lr"] = speed
        loss = wrongness(student, train[torch.randint(len(train), (BATCH,), device=device)])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1

    student.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    save_drawings(student, box, device, out / "final.png")
    print("best wrongness on new cats:", round(best, 3))


if __name__ == "__main__":
    main()
