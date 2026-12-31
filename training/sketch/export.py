"""Quantize a trained checkpoint to int8 and write the binary read by the C engine.

Run: python training/sketch/export.py
"""
import numpy as np
import torch

from build_vocab import DATA_DIR
from model import GRID_SIZE, VOCAB_SIZE
from tokenizer import PATCH_SIZE

MAGIC = 0x434D4143   # "CAMC" in little-endian byte order
VERSION = 1
N_HEADS = 4


def quantize_rows(weight):
    """Symmetric int8 quantization with one scale per row."""
    # WHY: per-row scales stop one large weight from reducing the precision of every other row
    scales = np.abs(weight).max(axis=1) / 127
    quantized = np.round(weight / scales[:, None]).astype(np.int8)
    return scales.astype(np.float32), quantized


def export_model(state, codebook, path):
    weights = {name: tensor.float().cpu().numpy() for name, tensor in state.items()}
    n_layers = len({name.split(".")[1] for name in weights if name.startswith("blocks.")})
    d_model = weights["token_embedding.weight"].shape[1]

    with open(path, "wb") as file:
        def write_float(name):
            file.write(weights[name].astype("<f4").tobytes())

        def write_linear(name):
            scales, quantized = quantize_rows(weights[f"{name}.weight"])
            file.write(scales.tobytes())
            write_float(f"{name}.bias")
            file.write(quantized.tobytes())

        def write_norm(name):
            write_float(f"{name}.weight")
            write_float(f"{name}.bias")

        header = [MAGIC, VERSION, VOCAB_SIZE, d_model, n_layers, N_HEADS, GRID_SIZE, PATCH_SIZE]
        file.write(np.array(header, "<u4").tobytes())
        scales, quantized = quantize_rows(weights["token_embedding.weight"])
        file.write(scales.tobytes())
        file.write(quantized.tobytes())
        write_float("row_embedding.weight")
        write_float("col_embedding.weight")
        for layer in range(n_layers):
            write_norm(f"blocks.{layer}.attn_norm")
            write_linear(f"blocks.{layer}.qkv")
            write_linear(f"blocks.{layer}.attn_out")
            write_norm(f"blocks.{layer}.mlp_norm")
            write_linear(f"blocks.{layer}.mlp.0")
            write_linear(f"blocks.{layer}.mlp.2")
        write_norm("final_norm")
        file.write(codebook.round().clip(0, 255).astype(np.uint8).tobytes())
        return file.tell()


def main():
    state = torch.load(DATA_DIR / "cats_small" / "best.pt", map_location="cpu", weights_only=True)
    path = DATA_DIR / "cats_small" / "model.bin"
    size = export_model(state, np.load(DATA_DIR / "codebook.npy"), path)
    print(f"{path}: {size:,} bytes")


if __name__ == "__main__":
    main()
