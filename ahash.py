"""
Average Hash (AHash) Implementation
=====================================
Reduces image to 8×8 grayscale, thresholds each pixel against the
global mean intensity, and produces a 64-bit binary descriptor.

Reference:
    Zauner, C. (2010). Implementation and Benchmarking of Perceptual
    Image Hash Functions. University of Applied Sciences Hagenberg.
"""

import numpy as np
from PIL import Image


def compute_ahash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    """
    Compute the Average Hash (AHash) of an image.

    Args:
        image:     PIL Image (any mode).
        hash_size: Grid size n; produces n*n bit hash. Default 8 → 64 bits.

    Returns:
        Binary hash as a 1-D numpy array of 0s and 1s (length = hash_size²).
    """
    # Step 1 – Resize to n×n (aggressive down-sample)
    img = image.convert("L").resize((hash_size, hash_size), Image.LANCZOS)

    # Step 2 – Convert pixel values to a flat numpy array
    pixels = np.array(img, dtype=np.float32).flatten()  # shape: (hash_size²,)

    # Step 3 – Compute mean luminance  μ = (1/M) Σ Iᵢ
    mean_intensity = pixels.mean()

    # Step 4 – Threshold: bit = 1 if pixel ≥ mean, else 0
    hash_bits = (pixels >= mean_intensity).astype(np.uint8)

    return hash_bits


def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
    """
    Compute Hamming distance between two binary hash arrays.

    Args:
        hash1, hash2: Binary numpy arrays of equal length.

    Returns:
        Number of bit positions that differ (integer).
    """
    if hash1.shape != hash2.shape:
        raise ValueError("Hash arrays must have the same length.")
    return int(np.sum(hash1 != hash2))


def hamming_similarity(hash1: np.ndarray, hash2: np.ndarray) -> float:
    """
    Normalised similarity score in [0, 1].

        s_hash = 1 − d_H(H1, H2) / 64

    Args:
        hash1, hash2: Binary numpy arrays (length 64).

    Returns:
        Float in [0, 1]; 1.0 means identical, 0.0 means maximally different.
    """
    n_bits = hash1.size
    return 1.0 - hamming_distance(hash1, hash2) / n_bits


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python ahash.py <image1> <image2>")
        sys.exit(1)

    img1 = Image.open(sys.argv[1])
    img2 = Image.open(sys.argv[2])

    h1 = compute_ahash(img1)
    h2 = compute_ahash(img2)

    dist = hamming_distance(h1, h2)
    sim  = hamming_similarity(h1, h2)

    print(f"AHash 1 : {''.join(map(str, h1))}")
    print(f"AHash 2 : {''.join(map(str, h2))}")
    print(f"Hamming distance : {dist}")
    print(f"Normalised similarity : {sim:.4f}")
