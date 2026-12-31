"""Compare the C engine with PyTorch on validation images. Run: python training/sketch/test_engine.py"""
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_vocab import DATA_DIR
from model import BOS_TOKEN, SEQ_LEN, VOCAB_SIZE, ImageTransformer

ENGINE_DIR = Path(__file__).parents[2] / "engine"
N_IMAGES = 24
MAX_LOSS_INCREASE = 0.02   # WHY: 0.02 nats is a 2% increase in perplexity


def main():
    subprocess.run(["make", "-s", "-C", ENGINE_DIR, "build/host"], check=True)
    model = ImageTransformer()
    model.load_state_dict(torch.load(DATA_DIR / "cats_small" / "best.pt", map_location="cpu", weights_only=True))
    model.eval()

    targets = torch.from_numpy(np.load(DATA_DIR / "val_tokens.npy")[:N_IMAGES].astype(np.int64))
    inputs = torch.cat([torch.full((N_IMAGES, 1), BOS_TOKEN), targets[:, :-1]], 1)
    with torch.no_grad():
        reference = model(inputs)
    result = subprocess.run([ENGINE_DIR / "build/host", DATA_DIR / "cats_small" / "model.bin", "logits"],
                            input=inputs.numpy().astype(np.int32).tobytes(), capture_output=True, check=True)
    engine = torch.from_numpy(np.frombuffer(result.stdout, np.float32).copy()).view(N_IMAGES, SEQ_LEN, VOCAB_SIZE)

    losses = [F.cross_entropy(x.reshape(-1, VOCAB_SIZE), targets.reshape(-1)).item() for x in (reference, engine)]
    agreement = (reference.argmax(-1) == engine.argmax(-1)).float().mean().item()
    print(f"loss: PyTorch float32 {losses[0]:.4f} | C engine int8 {losses[1]:.4f}")
    print(f"largest logit error: {(reference - engine).abs().max():.3f} | top-1 agreement: {agreement:.1%}")
    assert losses[1] - losses[0] < MAX_LOSS_INCREASE, "quantization loss is above the limit"


if __name__ == "__main__":
    main()
