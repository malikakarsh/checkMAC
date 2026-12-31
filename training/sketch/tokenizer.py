"""Image tokenizer: converts between grayscale images and sequences of patch tokens."""
import numpy as np
import torch

PATCH_SIZE = 4


def extract_patches(image):
    """Split an image into non-overlapping patches in row-major order."""
    patches = []
    for top in range(0, image.shape[0], PATCH_SIZE):
        for left in range(0, image.shape[1], PATCH_SIZE):
            patch = image[top:top + PATCH_SIZE, left:left + PATCH_SIZE]
            patches.append(patch)
    return patches


def nearest_token(patch, codebook):
    """Return the index of the codebook entry with the smallest squared error."""
    best_token, best_error = None, float("inf")
    for token, entry in enumerate(codebook):
        difference = patch.astype(float) - entry   # WHY: uint8 pixels cannot hold negative differences
        error = (difference**2).sum()
        if error < best_error:
            best_token, best_error = token, error
    return best_token


def nearest_tokens(patches, codebook):
    """Batched equivalent of nearest_token for flattened patches."""
    # WHY: chunks keep the distance matrix small enough for GPU memory
    return torch.cat([torch.cdist(chunk, codebook).argmin(1) for chunk in patches.split(20_000)])


def encode(images, codebook):
    """Convert a batch of images (N, H, W) to tokens (N, patches per image)."""
    n, height, width = images.shape
    pixels = torch.from_numpy(images.copy()).to(codebook.device).float()   # WHY: copy, as torch rejects flipped views
    patches = pixels.view(n, height // PATCH_SIZE, PATCH_SIZE, width // PATCH_SIZE, PATCH_SIZE).transpose(2, 3)
    return nearest_tokens(patches.reshape(-1, PATCH_SIZE**2), codebook).view(n, -1)


def decode(tokens, codebook):
    """Reconstruct a square image from its token sequence."""
    side = int(len(tokens) ** 0.5)
    patches = codebook[tokens].reshape(side, side, PATCH_SIZE, PATCH_SIZE)
    return patches.transpose(0, 2, 1, 3).reshape(side * PATCH_SIZE, side * PATCH_SIZE)


def split_inputs_targets(tokens):
    """Create next-token prediction pairs: each target is the token after its input."""
    inputs = tokens[:-1]
    targets = tokens[1:]
    return inputs, targets
