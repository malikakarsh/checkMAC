"""Tokenizer tests. Run: python training/sketch/test_tokenizer.py"""
import numpy as np
import torch

from tokenizer import decode, encode, extract_patches, nearest_token, split_inputs_targets


def test_extract_patches():
    patches = extract_patches(np.arange(64).reshape(8, 8))
    assert len(patches) == 4
    assert patches[1].tolist() == [[4, 5, 6, 7], [12, 13, 14, 15], [20, 21, 22, 23], [28, 29, 30, 31]]


def test_nearest_token():
    black, white = np.zeros((4, 4)), np.full((4, 4), 255)
    split = np.hstack([black[:, :2], white[:, :2]])
    patches = [white - 30, split * 0.8 + 20, black + 40]
    assert [nearest_token(patch, [black, white, split]) for patch in patches] == [1, 2, 0]


def test_encode_matches_reference():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (2, 96, 96), dtype=np.uint8)
    codebook = rng.integers(0, 256, (64, 4, 4)).astype(np.float32)
    tokens = encode(images, torch.from_numpy(codebook.reshape(64, -1)))
    expected = [[nearest_token(patch, codebook) for patch in extract_patches(image)] for image in images]
    assert tokens.tolist() == expected


def test_decode_inverts_encode():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    codebook = np.stack(extract_patches(image)).astype(np.float32)
    tokens = encode(image[None], torch.from_numpy(codebook.reshape(4, -1)))[0]
    assert np.array_equal(decode(tokens.numpy(), codebook), image)


def test_split_inputs_targets():
    assert split_inputs_targets([91, 91, 40, 7, 91]) == ([91, 91, 40, 7], [91, 40, 7, 91])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
