"""Convert the AFHQ cat photos to 96 x 96 line drawings.

Run: python training/sketch/prepare_images.py

The line-drawing network is from "Informative Drawings" (Chan et al., 2022);
its weights are sk_model2.pth from huggingface.co/lllyasviel/Annotators.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

DATA_DIR = Path(__file__).parents[2] / "data" / "afhq"
IMAGE_SIZE = 96     # WHY: small enough to train on while keeping eyes and whiskers visible
BATCH_SIZE = 16


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))

    def forward(self, x):
        return x + self.conv_block(x)


class LineDrawingGenerator(nn.Module):
    """Generator network. Module names must match the pretrained checkpoint."""

    def __init__(self):
        super().__init__()
        norm, relu = nn.InstanceNorm2d, nn.ReLU
        self.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), norm(64), relu())
        self.model1 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), norm(128), relu(),
                                    nn.Conv2d(128, 256, 3, 2, 1), norm(256), relu())
        self.model2 = nn.Sequential(*[ResidualBlock(256) for _ in range(3)])
        self.model3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), norm(128), relu(),
                                    nn.ConvTranspose2d(128, 64, 3, 2, 1, 1), norm(64), relu())
        self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Sigmoid())

    def forward(self, x):
        for stage in (self.model0, self.model1, self.model2, self.model3, self.model4):
            x = stage(x)
        return x


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = LineDrawingGenerator()
    model.load_state_dict(torch.load(DATA_DIR / "line_model.pth", map_location="cpu", weights_only=True))
    model.to(device).eval()
    for split in ("train", "val"):
        files, out = sorted((DATA_DIR / split).glob("*.jpg")), []
        for i in range(0, len(files), BATCH_SIZE):
            photos = np.stack([np.array(Image.open(f).convert("RGB")) for f in files[i:i + BATCH_SIZE]])
            x = torch.from_numpy(photos).to(device).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                lines = model(x).cpu()   # WHY: MPS cannot area-resize 512 to 96
                small = nn.functional.interpolate(lines, (IMAGE_SIZE, IMAGE_SIZE), mode="area")[:, 0]
            out.append((small ** 1.6 * 255).byte().numpy())   # WHY: downsampling fades thin lines, so darken them
        images = np.concatenate(out)
        np.save(DATA_DIR / f"{split}_images.npy", images)
        print(split, images.shape, "average brightness", round(float(images.mean()), 1))


if __name__ == "__main__":
    main()
