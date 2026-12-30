"""Turn every cat photo into a small pencil picture. Run once: python training/sketch/make_pictures.py

The line-drawing network is from "Informative Drawings" (Chan et al., 2022);
its weights are sk_model2.pth from huggingface.co/lllyasviel/Annotators.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

DATA = Path(__file__).parents[2] / "data" / "afhq"
SIZE = 96     # WHY 96: small enough to train on, big enough to keep the eyes and whiskers
BATCH = 16


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))

    def forward(self, x):
        return x + self.conv_block(x)


class LineModel(nn.Module):
    """Names and layers must match the downloaded weights."""

    def __init__(self):
        super().__init__()
        norm, relu = nn.InstanceNorm2d, nn.ReLU
        self.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), norm(64), relu())
        self.model1 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), norm(128), relu(),
                                    nn.Conv2d(128, 256, 3, 2, 1), norm(256), relu())
        self.model2 = nn.Sequential(*[Residual(256) for _ in range(3)])
        self.model3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), norm(128), relu(),
                                    nn.ConvTranspose2d(128, 64, 3, 2, 1, 1), norm(64), relu())
        self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Sigmoid())

    def forward(self, x):
        for part in (self.model0, self.model1, self.model2, self.model3, self.model4):
            x = part(x)
        return x


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = LineModel()
    model.load_state_dict(torch.load(DATA / "line_model.pth", map_location="cpu", weights_only=True))
    model.to(device).eval()
    for split in ("train", "val"):
        files, out = sorted((DATA / split).glob("*.jpg")), []
        for i in range(0, len(files), BATCH):
            photos = np.stack([np.array(Image.open(f).convert("RGB")) for f in files[i:i + BATCH]])
            x = torch.from_numpy(photos).to(device).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                lines = model(x).cpu()   # WHY cpu: the Mac GPU cannot shrink 512 to 96
                small = nn.functional.interpolate(lines, (SIZE, SIZE), mode="area")[:, 0]
            out.append((small ** 1.6 * 255).byte().numpy())   # WHY 1.6: shrinking fades lines, this darkens them
        pictures = np.concatenate(out)
        np.save(DATA / f"{split}_pictures.npy", pictures)
        print(split, pictures.shape, "average brightness", round(float(pictures.mean()), 1))


if __name__ == "__main__":
    main()
