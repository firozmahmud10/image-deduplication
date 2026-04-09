"""
Perceptual Hash (PHash) Implementation
=========================================
Applies a 2-D DCT to a 32×32 grayscale image, extracts the top-left 8×8
low-frequency block, and thresholds each coefficient against the block
median → 64-bit descriptor.

Reference:
    Zauner, C. (2010). Implementation and Benchmarking of Perceptual
    Image Hash Functions. University of Applied Sciences Hagenberg.
"""

import numpy as np
from PIL import Image
from scipy.fft import dctn


def compute_phash(image: Image.Image,
                  img_size: int = 32,
                  hash_size: int = 8) -> np.ndarray:
    """
    Compute the Perceptual Hash (PHash) of an image.

    Args:
        image:     PIL Image (any mode).
        img_size:  Side length before DCT application. Default 32.
        hash_size: Side length of the low-frequency sub-block. Default 8
                   → 64-bit hash.

    Returns:
        Binary hash as a 1-D numpy array (length = hash_size²).
    """
    # Step 1 – Resize to img_size × img_size and convert to grayscale
    img = image.convert("L").resize((img_size, img_size), Image.LANCZOS)
    pixels = np.array(img, dtype=np.float32)  # shape: (img_size, img_size)

    # Step 2 – Apply 2-D Type-II DCT (standard definition)
    #   F(u,v) = (1/4) C_u C_v  Σ_i Σ_j  I(i,j) cos[...] cos[...]
    dct_matrix = dctn(pixels, type=2, norm="ortho")  # shape: (32, 32)

    # Step 3 – Retain only the top-left hash_size × hash_size block
    low_freq = dct_matrix[:hash_size, :hash_size]  # shape: (8, 8)

    # Step 4 – Median threshold: η = median(F_8×8)
    #   H(i,j) = 1 if F(i,j) ≥ η, else 0
    median_val = np.median(low_freq)
    hash_bits  = (low_freq >= median_val).flatten().astype(np.uint8)

    return hash_bits


def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
    """Number of differing bit positions between two binary hash arrays."""
    if hash1.shape != hash2.shape:
        raise ValueError("Hash arrays must have the same length.")
    return int(np.sum(hash1 != hash2))


def hamming_similarity(hash1: np.ndarray, hash2: np.ndarray) -> float:
    """
    Normalised similarity in [0, 1].

        s_hash = 1 − d_H / n_bits
    """
    return 1.0 - hamming_distance(hash1, hash2) / hash1.size


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python phash.py <image1> <image2>")
        sys.exit(1)

    img1 = Image.open(sys.argv[1])
    img2 = Image.open(sys.argv[2])

    h1 = compute_phash(img1)
    h2 = compute_phash(img2)

    dist = hamming_distance(h1, h2)
    sim  = hamming_similarity(h1, h2)

    print(f"PHash 1 : {''.join(map(str, h1))}")
    print(f"PHash 2 : {''.join(map(str, h2))}")
    print(f"Hamming distance : {dist}")
    print(f"Normalised similarity : {sim:.4f}")
