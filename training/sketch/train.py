"""Train the image transformer. Run: python training/sketch/train.py --minutes 25"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from build_vocab import DATA_DIR
from model import BOS_TOKEN, VOCAB_SIZE, ImageTransformer
from tokenizer import decode, encode, split_inputs_targets

BATCH_SIZE = 32
MAX_LR = 6e-4
WARMUP_STEPS = 200


def compute_loss(model, tokens):
    """Mean next-token cross-entropy, in nats per token."""
    bos = torch.full((len(tokens), 1), BOS_TOKEN, device=tokens.device)
    # WHY: transpose so that the split runs along the sequence, not the batch
    inputs, targets = split_inputs_targets(torch.cat([bos, tokens], 1).T)
    return F.cross_entropy(model(inputs.T).reshape(-1, VOCAB_SIZE), targets.T.reshape(-1))


@torch.no_grad()
def evaluate(model, tokens):
    model.eval()
    total = sum(compute_loss(model, batch).item() * len(batch) for batch in tokens.split(50))
    model.train()
    return total / len(tokens)


def save_samples(model, codebook, path):
    """Generate eight images and save them as a 2 x 4 contact sheet."""
    images = [decode(tokens, codebook) for tokens in model.generate(8).cpu().numpy()]
    sheet = np.vstack([np.hstack(images[:4]), np.hstack(images[4:])]).clip(0, 255).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.BICUBIC).save(path)
    model.train()


def learning_rate(step, progress):
    """Linear warmup, then cosine decay to 5% of the maximum."""
    warmup = min(1, (step + 1) / WARMUP_STEPS)
    decay = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
    return MAX_LR * warmup * decay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=25)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--name", default="cats_small", help="output directory under data/afhq")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    output_dir = DATA_DIR / args.name
    output_dir.mkdir(exist_ok=True)

    codebook = np.load(DATA_DIR / "codebook.npy")
    flat_codebook = torch.from_numpy(codebook.reshape(VOCAB_SIZE, -1)).to(device)
    images = np.load(DATA_DIR / "train_images.npy")
    # WHY: horizontal flips double the training set at no cost
    train_tokens = torch.cat([encode(x, flat_codebook) for x in (images, images[:, :, ::-1])])
    val_tokens = encode(np.load(DATA_DIR / "val_images.npy"), flat_codebook)

    model = ImageTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"training images: {len(train_tokens)} | parameters: {n_params:,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.05)

    start_time, step, best_loss = time.time(), 0, float("inf")
    while True:
        progress = min(1, (time.time() - start_time) / (args.minutes * 60))
        if step % args.eval_interval == 0 or progress == 1:
            val_loss = evaluate(model, val_tokens)
            print(f"step {step:6d} | {progress:4.0%} | val loss {val_loss:.3f}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), output_dir / "best.pt")
            if step % (args.eval_interval * 4) == 0:
                save_samples(model, codebook, output_dir / f"step_{step:06d}.png")
        if progress == 1:
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, progress)
        batch = train_tokens[torch.randint(len(train_tokens), (BATCH_SIZE,), device=device)]
        loss = compute_loss(model, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

    model.load_state_dict(torch.load(output_dir / "best.pt", weights_only=True))
    save_samples(model, codebook, output_dir / "final.png")
    print(f"best val loss: {best_loss:.3f}")


if __name__ == "__main__":
    main()
